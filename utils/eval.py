import re
import math
from typing import Dict, Tuple
from collections import OrderedDict, defaultdict

import torch
from torch.nn import functional as F

import Levenshtein
from utils.interp import generate_with_cache
from utils.metric import aln_acc
from prep.align_reason_simple import get_matrices, trace_matrix_to_dag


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
      'dag':     r'(D=\[\[.*?\]\])',
      'tracing': r'('
                 r'(?:D\[\d+,\d+\]=.*\n)+'          # all the colon‐terminated steps
                 r'D\[\d+,\d+\]=\d+\s\.'             # the sentinel “000 .” line
                 r')\n',                             # stop before its trailing newline
      'output':  r'(?<=\.\n)([ACGT\-]+,\s*[ACGT\-]+)\n',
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
    region_order = ['input','mat','dag','tracing','output']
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

def compute_attention_circuit_batch_fast(decoded_chars_batch, attn_cache_batch):
    """
    Same signature as before, but vectorizes over the batch.

    decoded_chars_batch: List of B examples (each a List[str] of length S)
    attn_cache_batch   : { layer: Tensor of shape (B, H, S, S) }

    Returns:
      mapping (query_region, key_region, layer) -> avg_attention_fraction
      averaged over B examples and H heads, each ∈ [0,1].
    """

    # 1) Regions & causal pairs (unchanged)
    region_order = ['input','mat','dag','tracing','output']
    region_pairs = [
        (query, key)
        for i, query in enumerate(region_order)
        for key in region_order[:i+1]
    ]

    B = len(decoded_chars_batch)
    sum_mass = {}

    # 2) Pre-parse once per example
    partitions_batch = [
        parse_scratchpad_to_partitions(chars[:-1])
        for chars in decoded_chars_batch
    ]

    # 3) For each layer, do all examples in one go
    for layer, A in attn_cache_batch.items():
        # A: (B, H, S, S)
        # average over heads → (B, S, S)
        mean_attn = A.mean(dim=1)

        for query_region, key_region in region_pairs:
            # collect all q-idxs and k-idxs
            q_idx_lists = [parts[query_region] for parts in partitions_batch]
            k_idx_lists = [parts[key_region]   for parts in partitions_batch]

            # skip if _all_ are empty
            if all(len(q)==0 or len(k)==0 for q, k in zip(q_idx_lists, k_idx_lists)):
                continue

            # Now build a padded tensor of indices so we can batch‐index:
            # We'll do per‐example indexing in one go by stacking masks:
            # mask_q: (B, S)  mask_k: (B, S)
            S = mean_attn.shape[-1]
            mask_q = torch.zeros((B, S), device=mean_attn.device, dtype=torch.bool)
            mask_k = torch.zeros((B, S), device=mean_attn.device, dtype=torch.bool)
            for i, (q_idxs, k_idxs) in enumerate(zip(q_idx_lists, k_idx_lists)):
                if q_idxs: mask_q[i, q_idxs] = True
                if k_idxs: mask_k[i, k_idxs] = True

            # Now compute per‐example sums:
            # mean_attn: (B, S, S)
            # mask_q.unsqueeze(-1): (B, S, 1)
            # mask_k.unsqueeze(-2): (B, 1, S)
            # broadcast multiply → (B, S, S), then sum over last two dims
            region_mass = (
                mean_attn
                * mask_q.unsqueeze(-1)
                * mask_k.unsqueeze(-2)
            ).sum(dim=(1,2))  # shape (B,)

            # average per query‐token instead of per‐matrix‐cell:
            # divide each example by its #query-tokens
            q_counts = torch.tensor([len(q) for q in q_idx_lists],
                                     dtype=region_mass.dtype,
                                     device=region_mass.device)
            # avoid div/0
            valid = q_counts > 0
            region_mass[valid] /= q_counts[valid]

            # finally average over the batch
            avg = region_mass.mean().item()
            sum_mass[(query_region, key_region, layer)] = avg

    return sum_mass

@torch.no_grad()
def generate_stage_batch_in_train(
        model, 
        start, 
        tgt, 
        max_new_tokens, 
        stage,
        temperature=1.0, 
        top_k=1
    ):
    pred= model.generate(start, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    pred_steps = [p[len(start[0]):len(start[0])+len(t)].tolist() for p, t in zip(pred, tgt)]
    tgt = [t.tolist() for t in tgt]

    components_acc = {
        f"{stage}_acc": [],
    }

    components_acc[f"{stage}_acc"] = aln_acc(pred_steps, tgt)

    return components_acc

@torch.no_grad()
def generate_align_batch_in_train(
        model, 
        start, 
        tgt, 
        max_new_tokens, 
        decoder, 
        use_reason,
        temperature=1.0, 
        top_k=1,
        dset_name=''
    ):
    if use_reason:
        pred, caches = generate_with_cache(model, start, max_new_tokens, temperature=temperature, top_k=top_k)
    else:
        pred = model.generate(start, max_new_tokens, temperature=1.0, top_k=1)

    pred_steps = [decoder(p) for p in pred.tolist()]


    components_acc = {
        "aln_acc": [],
    }

    # evaluate intermediate step components if scratchpad format
    if use_reason:
        # compute attention circuit
        attn_cache = OrderedDict(
            (layer, caches[layer]["attn_cache"]["attn_pattern"]) for layer in range(model.config.n_layer)
        )
        attn_avg = compute_attention_circuit_batch(pred_steps, attn_cache)

        seqs = [(str(t).replace('-', '').split(', ')) for t in tgt]
        pred = [p.split('.\n')[-1].split('\n')[0] for p in pred_steps]
        mat_pred = [re.search(r'M=\[\[.*?\]\]', p).group(0)[2:] if re.search(r'M=\[\[.*?\]\]', p) else '' for p in pred_steps]
        dag_pred = [re.search(r'D=\[\[.*?\]\]', p).group(0)[2:] if re.search(r'D=\[\[.*?\]\]', p) else '' for p in pred_steps]

        mat_tgt = []
        dag_tgt = []
        for i in range(len(seqs)):
            M, D = get_matrices(seqs[i][0], seqs[i][1])
            M = [[int(e) for e in row] for row in M]
            D = trace_matrix_to_dag(D)
            D = [[f"{e:03b}" for e in row] for row in D]
            rows = [f"[{', '.join(row)}]" for row in D]
            D = f"[{', '.join(rows)}]"

            mat_tgt.append(str(M))
            dag_tgt.append(D)
        # log mat_acc & dag_acc to check the reasoning process is valid.
        # dag_acc is logged if it's not nodag dataset
        components_acc["mat_acc"] = aln_acc(mat_pred, mat_tgt)
        components_acc["dag_acc"] = aln_acc(dag_pred, dag_tgt) if 'nodag' not in dset_name else None

    else:
        seqs = [(str(t).replace('-', '').split(',')) for t in tgt]
        pred = [p.split('>')[-1].split('$')[0].split('\n')[0] for p in pred_steps]
        attn_avg = None

    components_acc["aln_acc"] = aln_acc(pred, tgt)
    decoding = [''.join(p) for p in pred_steps]
    return decoding, components_acc, attn_avg

if __name__ == '__main__':
    import pickle

    # meta_path = "data/align5e_reason_simple/meta.pkl"
    # with open(meta_path, 'rb') as f:
    #     meta = pickle.load(f)
    # meta_vocab_size = meta['vocab_size']
    # print(f"found vocab_size = {meta_vocab_size} (from {meta_path})")
    # stoi, itos = meta['stoi'], meta['itos']
    # encode = lambda s: [stoi[c] for c in s]
    # decode = lambda l: ''.join([itos[i] for i in l])
    
    with open('scratchpad_ex.txt', 'r') as g:
        text = g.read()

    partitions = parse_scratchpad_to_partitions(text)
    print(partitions)