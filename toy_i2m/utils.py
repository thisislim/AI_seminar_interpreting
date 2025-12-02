import os
import re
import torch
import math
import ast
import wandb
from typing import Dict, Tuple
import numpy as np

from model.positional import apply_rotary_emb
from torch.nn import functional as F
from collections import OrderedDict, defaultdict
from matplotlib import pyplot as plt
import seaborn as sns


def collate_by_length(batch):
    grouped_batches = {}
    # Group samples by the length of the first tensor (start)
    for sample in batch:
        start, tgt= sample
        length = len(start)

        if length not in grouped_batches:
            grouped_batches[length] = {"start": [], "tgt": []}

        grouped_batches[length]["start"].append(start)
        grouped_batches[length]["tgt"].append(tgt)

    # Convert each group to tensors
    output_batches = []
    for length, group in grouped_batches.items():
        start_tensor = torch.stack(group["start"])  # Shape: [group_size, length]
        tgt_tensor = group["tgt"]      # Shape: [group_size, length]

        output_batches.append((start_tensor, tgt_tensor))

    return output_batches


class DataFetcher:
    def __init__(self, data_dir, split, block_size, batch_size, encoder, device=None):
        with open(os.path.join(data_dir, f"{split}.txt"), "r") as f:
            self.data = f.read()
        self.data = np.array(encoder(self.data), dtype=np.uint64)
        
        self.block_size = block_size
        self.batch_size = batch_size
        self.length = len(self.data)
        self.device = device

    def get_batch(self):
        # For ntp, treat the entire data as one long sequence
        ix = torch.randint(self.length - self.block_size, (self.batch_size,))
        x = torch.stack([torch.from_numpy((self.data[i:i+self.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((self.data[i+1:i+1+self.block_size]).astype(np.int64)) for i in ix])
        m = None
        if 'cuda' in self.device:
            # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            x = x.pin_memory().to(self.device, non_blocking=True) 
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y, m

class TestDataset(torch.utils.data.Dataset):
    
    def __init__(self, data_dir, split, encoder, device=None):
        super().__init__()
        # evaluate with val set for now TODO: split test set?
        with open(os.path.join(data_dir, f"{split}.txt"), "r") as f:
            self.data = f.read().split("\n\n")
        self.target = [d.split("=")[-1].strip() for d in self.data]
        self.data = [np.array(encoder(f"{d.split('Target:\n')[0]}Target:\n")) for d in self.data]
        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        start = torch.from_numpy(self.data[idx].astype(np.int64))
        tgt = np.array(self.target[idx])
        if 'cuda' in self.device:
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            start = start.pin_memory().to(self.device, non_blocking=True)
        else:
            start = start.to(self.device)
        return start, tgt
    
@torch.no_grad()
def attn_generic_forward_hook(model, x, freqs_cis=None):
    """
    A forward hook to cache generic attention map.
    Args:
        model: neural network model.
        x: model forward input.
        freqs_cis: rotary embedding frequencies.
    Returns:
        y: output of causal attention
        att: attention weight cache
    """
    B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

    # calculate query, key, values for all heads in batch and move head forward to be the batch dim
    q, k, v  = model.c_attn(x).split(model.n_embd, dim=2)
    k = k.view(B, T, model.n_head, C // model.n_head) # (B, nh, hs, T)
    q = q.view(B, T, model.n_head, C // model.n_head) # (B, nh, hs, T)
    v = v.view(B, T, model.n_head, C // model.n_head).transpose(1, 2) # (B, nh, T, hs)

    if model.rope:
        q, k = apply_rotary_emb(q, k, freqs_cis=freqs_cis)
    q = q.transpose(1, 2) # (B, nh, T, hs)
    k = k.transpose(1, 2) # (B, nh, T, hs)

    mask = torch.tril(torch.ones(T, T)).view(1, 1, T, T).to(x.device)
    # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
    # manual implementation of attention
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
    att = att.masked_fill(mask[:,:,:T,:T] == 0, float('-inf'))
    att = F.softmax(att, dim=-1)
    y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
    y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

    cache = {
        "weighted_v": y,
        "attn_pattern": att,
    }

    # output projection
    y = model.c_proj(y)
    return y, cache

@torch.no_grad()
def gpt_block_forward_hook(model, x, freqs_cis=None, with_cache=True):
    """
    GPT Block forward hook.
    Args:
        model: neural network model.
        x: model forward input.
        freqs_cis: Bool(utilize rotary embedding frequencies).
        cache_attn: Bool(save attention cache)
    Returns:
        x: Tranformer Block output
        attn: (Optional) OrderedDict (attention weight caches)
    """
    if with_cache:
        attn_act, attn_cache = attn_generic_forward_hook(model.attn, model.ln_1(x), freqs_cis=freqs_cis)
    else: 
        attn_act = model.attn(model.ln_1(x), freqs_cis)
    x = x + attn_act
    mlp_act = model.mlp(model.ln_2(x))
    x = x + mlp_act
    
    if with_cache:
        cache = {
            "attn": attn_act,
            "mlp":mlp_act,
            "attn_cache": attn_cache,
        }
        return x, cache
    return x

@torch.no_grad()
def gpt_forward_hook(model, x, with_cache=True, is_batched=True):
    """
    GPT forward hook.
    Args:
        model: torch.nn.Module.
        x: torch.Tensor.
        cache_attn: Bool(save attention cache)
        is_batched: Bool(is batched or single input).
    Returns:
        logits: torch.Tensor. 
        attn: OrderedDict or None. (attention weight caches)
    """
    if not is_batched and x.dim() < 2: # check if input is batched or not
        x = x.unsqueeze(0)

    device = x.device
    b, t = x.size()
    assert t <= model.config.block_size, \
        f"Cannot forward sequence of length {t}, block size is only {model.config.block_size}"

    # forward the GPT model itmodel
    tok_emb = model.transformer.wte(x) # token embeddings of shape (b, t, n_embd)

    # absolute positional embedding
    if model.config.pos_emb == "abs":
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
        pos_emb = model.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
    # abacus positional embedding
    elif model.config.pos_emb == "abacus":
        pos_emb = model.transformer.wpe(x)
    else:
        pos_emb = 0
    
    if model.freqs_cis is not None:
        model.freqs_cis = model.freqs_cis.to(device)
    
    x = model.transformer.drop(tok_emb + pos_emb)

    gpt_caches = OrderedDict() if with_cache else None
    # iterate over GPT Block
    for i, block in enumerate(model.transformer.h):
        if model.freqs_cis is not None:
            hook_out = gpt_block_forward_hook(block, x, freqs_cis=model.freqs_cis[:x.shape[1]], with_cache=with_cache)
        else: 
            hook_out = gpt_block_forward_hook(block, x, with_cache=with_cache)
        # cache attention
        if with_cache and isinstance(hook_out, Tuple):
            gpt_caches[i] = hook_out[1]
            hook_out = hook_out[0]
        x = hook_out

    x = model.transformer.ln_f(x)
    logits = model.lm_head(x)

    return logits, gpt_caches

@torch.no_grad()
def generate_with_cache(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    is_batched = True if idx.dim() == 2 else False
    if not is_batched and idx.dim() < 2:
        idx = idx.unsqueeze(0)
    for _ in range(max_new_tokens):
        # if the sequence context is growing too long, crop it at block_size
        idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size:]
        # forward the model with gpt_forward_hook to get attention caches
        logits, gpt_cache = gpt_forward_hook(model, idx_cond, with_cache=True, is_batched=is_batched)
        # pluck the logits at the final step and scale by desired temperature
        logits = logits[:, -1, :] / temperature
        # crop the top k logits
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        # idx_next = torch.argmax(probs, dim=-1)
        idx = torch.cat((idx, idx_next), dim=1)
    if not is_batched:
        idx = idx.squeeze(0)
    return idx, gpt_cache


def parse_scratchpad_to_partitions(text):
    """
    Given the raw generated scratchpad string, locate the character‐spans
    of each of the five partitions:
      - input      (after "Input:")
      - M          (the score matrix after "Target:")
      - D          (the DAG matrix after "D=[")
      - tracing    (the series of "D[i,j]=..." lines)
      - output     (the final aligned strings)
    Then map those spans into lists of token‐indices via the tokenizer's
    offset mappings.
    """
    # 1) regexes to capture each partition's CHAR span
    patterns = {
      'input':   r'Input:(.*?)(?=Target:)',
      'mat':     r'(M=\[\[.*?\]\])',
    }

    spans: Dict[str, Tuple[int,int]] = {}
    for name, pat in patterns.items():
        m = re.search(pat, text, flags=re.S)
        if not m:
            spans[name] = (None, None)
        else:
            spans[name] = (m.start(1), m.end(1))

    partitions = {name: [] for name in patterns}
    # each char‐token index i corresponds to text[i]
    for i in range(len(text)):
        for name, (s0, s1) in spans.items():
            if s0 is not None and i >= s0 and i < s1:
                partitions[name].append(i)
    return partitions


def compute_attention_circuit_batch(decoded_chars_batch, attn_cache_batch):
    """
    decoded_chars_batch: List of B examples (each a List[str] of length S)
    attn_cache_batch   : { layer: Tensor of shape (B, H, S, S) }

    Returns:
      mapping (query_region, key_region, layer) -> avg_attention_fraction
      where “avg” is over B examples and H heads, and each value ∈ [0,1].
    """

    # 1) define your 5 regions in the prompt order
    region_order = ['input','mat']
    # build all causal query→key pairs:
    # each region may attend to itself and any earlier region in the list
    region_pairs = [
        (query, key)
        for i, query in enumerate(region_order)
        for key in region_order[:i+1]
    ]

    B = len(decoded_chars_batch)
    sum_mass = defaultdict(float)

    # 2) for each example in batch
    for i, chars in enumerate(decoded_chars_batch):
        # parse into character‐index partitions
        parts = parse_scratchpad_to_partitions(chars[:-1])

        # print(f"[Debug] Example {i} partitions:")
        # for region in region_order:
        #     idxs = parts.get(region, [])
        #     text_region = ''.join(chars[j] for j in idxs) if idxs else "<empty>"
        #     print(f"  {region}: \"{text_region}\"")
        # print()

        # 3) for each layer: average over heads once
        for layer, A in attn_cache_batch.items():
            mean_attn = A.mean(dim=1)
            M_i = mean_attn[i]  # (S, S)

            # 4) sum each allowed query→key region flow
            for query_region, key_region in region_pairs:
                q_idxs = parts[query_region]
                k_idxs = parts[key_region]
                if not q_idxs or not k_idxs:
                    continue

                sub = M_i[q_idxs][:, k_idxs]      # shape (#q, #k)
                # normalize by number of query tokens → fraction ∈ [0,1]
                # avg_per_query = sub.sum().item() / len(q_idxs)
                avg_per_query = sub.mean().item()
                sum_mass[(query_region, key_region, layer)] += avg_per_query

    # 5) average over B examples
    avg_mass = {
        (qr, kr, layer): total / B
        for (qr, kr, layer), total in sum_mass.items()
    }
    return avg_mass

def aln_acc(pred, target, mask=None):
    # """
    # Args:
    #     pred: token idx predicted by model. (B, N)
    #     target: target label. (B, N)
    #     mask: compute accuracy where mask is True. Defaults to None.

    # Returns:
    #     acc: Tensor. 1 at correctly predicted position. (B,)
    # """
    # if mask is not None:
    #     acc = [torch.eq(pred[i][m], target[i][m]).float() for i, m in enumerate(mask)]
    # else:
    #     acc = [torch.eq(pred[i], target[i]).float() for i in range(0, target.shape[0])]

    # # wrap list of tensors to tensor
    # acc = torch.Tensor([a.mean() for a in acc])
    # return (1 == acc).float()
    # print(type(pred), type(target))
    acc = [float(p == t) for p, t in zip(pred, target)]
    return torch.Tensor(acc)

@torch.no_grad()
def generate_align_batch_in_train(
        model, 
        start, 
        tgt, 
        max_new_tokens, 
        decoder, 
        device,
        temperature=1.0, 
        top_k=1,
    ):

    pred = model.generate(start, max_new_tokens, temperature=temperature, top_k=top_k)
    # pred, caches = generate_with_cache(model, start, max_new_tokens, temperature=temperature, top_k=top_k)
    pred_steps = [decoder(p) for p in pred.tolist()]
    
    components_acc = {
        "mat_acc": [],
        "mat_cell_acc": None,   
    }

    # compute attention circuit
    # attn_cache = OrderedDict(
    #     (layer, caches[layer]["attn_cache"]["attn_pattern"]) for layer in range(model.config.n_layer)
    # )
    # attn_avg = compute_attention_circuit_batch(pred_steps, attn_cache)

    mat_pred = [re.search(r'M=\[\[.*?\]\]', p).group(0)[2:] if re.search(r'M=\[\[.*?\]\]', p) else '' for p in pred_steps]
    mat_tgt = [str(t) for t in tgt]
    components_acc["mat_acc"] = aln_acc(mat_pred, mat_tgt)
    decoding = [''.join(p) for p in pred_steps]
    
    # cell-wise acc
    try:
        cell_acc = matrix_position_acc(mat_pred, mat_tgt, device)
        if cell_acc is not None:
            components_acc["mat_cell_acc"] = cell_acc
    except ValueError as e:
        print(f"[WARN] Skipping cell-wise acc: {e}")

    return decoding, components_acc

def matrix_position_acc(mat_preds, mat_tgts, device):
    """
    Compare matrices element-wise across batch and return accuracy per cell position.
    mat_preds, mat_tgts: list of strings like '[[1, 2], [3, 4]]'

    Returns:
        acc_matrix: 2D numpy array (H, W) with accuracy per position
                    (same shape as the first tgt matrix)
    Notes:
        If a prediction has a different shape than its target,
        it's counted as fully incorrect across all positions.
    """

    # target shape
    try:
        tgt0 = np.array(ast.literal_eval(mat_tgts[0]))
        H, W = tgt0.shape
    except Exception as e:
        raise ValueError(f"Parsing error in first target: {mat_tgts[0]}") from e

    correct = np.zeros((H, W), dtype=np.int32)
    total   = np.zeros((H, W), dtype=np.int32)

    for pred_str, tgt_str in zip(mat_preds, mat_tgts):
        try:
            pred = np.array(ast.literal_eval(pred_str))
            tgt  = np.array(ast.literal_eval(tgt_str))
        except Exception:
            total += 1
            continue

        if pred.shape != tgt.shape or pred.shape != (H, W):
            total += 1
            continue

        # cell-wise comparison
        for i in range(H):
            for j in range(W):
                total[i, j] += 1
                if pred[i, j] == tgt[i, j]:
                    correct[i, j] += 1

    acc_matrix = correct / np.maximum(total, 1)
    return torch.tensor(acc_matrix, dtype=torch.float32, device=device)


def log_mat_cell_acc_heatmap(mat_cell_acc, step):
    """
    Logs a heatmap of matrix cell-wise accuracy to wandb.

    Args:
        mat_cell_acc (np.ndarray): (H, W) array with accuracy per cell position.
        step (int): current training step (iter_num).
    """
    if mat_cell_acc is None:
        print("[WARN] mat_cell_acc is None, skipping heatmap logging.")
        return

    if not isinstance(mat_cell_acc, np.ndarray):
        mat_cell_acc = np.array(mat_cell_acc)

    if mat_cell_acc.ndim != 2:
        raise ValueError(f"mat_cell_acc must be 2D array, got shape {mat_cell_acc.shape}")

    # heatmap settings
    cell_size = 0.8
    fig_w = mat_cell_acc.shape[1] * cell_size
    fig_h = mat_cell_acc.shape[0] * cell_size

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        mat_cell_acc, 
        annot=True, fmt=".2f", cmap="viridis",
        cbar=True, ax=ax,
        vmin=0.0, vmax=1.0,
        xticklabels=[f"col{j}" for j in range(mat_cell_acc.shape[1])],
        yticklabels=[f"row{i}" for i in range(mat_cell_acc.shape[0])]
    )
    ax.set_title(f"Matrix Cell-wise Accuracy (step {step})", fontsize=14)
    img = wandb.Image(fig)
    plt.close(fig)

    return img