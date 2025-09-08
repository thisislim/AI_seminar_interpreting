import math
from typing import Tuple
from collections import OrderedDict

import torch
from torch.nn import functional as F

from model.positional import apply_rotary_emb
from utils.sequence import extract_decoded_seq_aln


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

# decompose attention by edit operations
def decompose_attn_by_editops(attn, tokens):
    """
    Returns attention decomposed by match 
    Args:
        attn: torch.Tensor (n_head, L, L)
        tokens: List. list of decoded strings
    Returns:
        decomposed attention
    """

    # get a1 & a2 start position
    a1_start = tokens.index("[ALN]") 
    _, _, a1, a2 = extract_decoded_seq_aln(''.join(tokens))

    if a1 == a2 or None in (a1, a2):
        raise Exception(f"failed to extract alignment from {''.join(tokens)}")

    a2_start = a1_start + tokens[a1_start:].index("[SEP]")
    
    dec_keys = ["match", "ins", "del", "sub"]
    decomposed = {k:torch.zeros_like(attn) for k in dec_keys}

    # extract attention according to alignment a1[i] & a2[i]
    for i, (ch1, ch2) in enumerate(zip(a1, a2)):
        # match
        if ch1 == ch2:
            a1_pos, a2_pos = a1_start + i, a2_start + i
            decomposed["match"][:, a1_pos, :] = attn[:, a1_pos, :]
            decomposed["match"][:, a2_pos, :] = attn[:, a2_pos, :]
        # ins/del
        elif ch1 == "-":
            a1_pos, a2_pos = a1_start + i, a2_start + i
            decomposed["del"][:, a1_pos, :] = attn[:, a1_pos, :]
            decomposed["ins"][:, a2_pos, :] = attn[:, a2_pos, :]
        elif ch2 == "-":
            a1_pos, a2_pos = a1_start + i, a2_start + i
            decomposed["ins"][:, a1_pos, :] = attn[:, a1_pos, :]
            decomposed["del"][:, a2_pos, :] = attn[:, a2_pos, :]
        # sub
        elif ch1 != ch2 and not (ch1 == "-" or ch2 == "-"):
            a1_pos, a2_pos = a1_start + i, a2_start + i
            decomposed["sub"][:, a1_pos, :] = attn[:, a1_pos, :]
            decomposed["sub"][:, a2_pos, :] = attn[:, a2_pos, :]
    # TODO add decomposition by special tokens
    return decomposed

def convert_to_pos_base_attn(attn):
    """
    Args:
        attn: torch.Tensor (B, nheads, L, L)
    Returns:
        pos_attn: torch.Tensor (nheads, distance) position based attention
    """
    bsz, nhead, L, _ = attn.shape
    pos_attn = torch.zeros(bsz, nhead, L)

    for b in range(bsz):
        for h in range(nhead):
            for d in range(pos_attn.shape[-1]):
                pos_attn[b, h, d] = torch.mean(torch.diag(attn[b, h], diagonal=-d))

    pos_attn = torch.mean(pos_attn, dim=0)
    return pos_attn

@torch.no_grad()
def probing_forward_hook(model, idx):
    """
    A forward hook to extract last layer hidden state for Linear Probing.
    Args:
        model: The neural network model to probe.
        idx: token indices of prompt.
    Returns:
        last layer's hidden state
    """
    device = idx.device
    b, t = idx.size()
    assert t <= model.config.block_size, \
        f"Cannot forward sequence of length {t}, block size is only {model.config.block_size}"

    # forward the GPT model itmodel
    tok_emb = model.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)

    # absolute positional embedding
    if model.config.pos_emb == "abs":
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
        pos_emb = model.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
    # abacus positional embedding
    elif model.config.pos_emb == "abacus":
        pos_emb = model.transformer.wpe(idx)
    else:
        pos_emb = 0
    
    if model.freqs_cis is not None:
        model.freqs_cis = model.freqs_cis.to(device)
    
    x = model.transformer.drop(tok_emb + pos_emb)
    for block in model.transformer.h:
        x = block(x, model.freqs_cis[:x.shape[1]]) if model.freqs_cis is not None else block(x)
    x = model.transformer.ln_f(x)

    # return hidden states before lm_head
    return x