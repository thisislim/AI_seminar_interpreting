"""
Prepare the DNA align dataset for character-level language modeling.
Save train/val/test as txt files. 
"""
import os
import json
import pickle
from random import shuffle

import numpy as np
from omegaconf import OmegaConf
from Bio import pairwise2

from utils.sequence import generate_aln, sample_train_balanced
from configurator import resolve_config_from_cli


def set_dataset_name(config):
    opts = "".join(
        k for k, v in zip(
            "rejbv", 
            [config.reverse, config.exhaustive, config.joint, config.pad_between, config.varying_len]
        ) if v
    )
    return f"align{config.seq_len}{opts}_i2m", opts

def get_matrices(seqA, seqB):
    match_fn = pairwise2.identity_match(5, -4) # match, mismatch
    gap_A_fn = pairwise2.affine_penalty(-5, -5, 0) # gapopen, gapextend, penalize_extend_when_opening
    gap_B_fn = pairwise2.affine_penalty(-5, -5, 0) # DO NOT CHANGE "penalize_extend_when_opening"

    open_A, extend_A = gap_A_fn.open, gap_A_fn.extend
    open_B, extend_B = gap_B_fn.open, gap_B_fn.extend

    matrices = pairwise2._make_score_matrix_fast(
        seqA, seqB, match_fn, open_A, extend_A, open_B, extend_B,
        False, (True, True), True, False # penalize_extend_when_opening, (penalize_end_gaps), align_globally, score_only
    )
    return matrices[0], matrices[1]

def make_single_scratchpad_simple(s1, s2, M):
    M = [[int(e) for e in row] for row in M]
    final_output = f"Input:\n{s1}, {s2}\nTarget:\n"
    final_output += f"M={M}\n"
    return final_output

def write_scratchpad_simple(file_path, data):
    print(f"make & write scratchpad_simple to {file_path}")
    pmpt_len = []
    with open(file_path, "w") as f:
        for item in data:
            score_matrix, _ = get_matrices(item['seq1'], item['seq2'])
            prompt = make_single_scratchpad_simple(
                item['seq1'], item['seq2'],
                score_matrix
            )
            pmpt_len.append(len(prompt))
            f.write(f"{prompt}\n")
    print(f"sample avg len: {sum(pmpt_len) / len(pmpt_len)}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.relpath(__file__))
    config = resolve_config_from_cli()
    if not hasattr(config, 'bpe'):
        config.bpe = False
    print(OmegaConf.to_yaml(config))

    # ensure to sample non-redundant sequences
    random_sample = hasattr(config, 'num_sample')

    # make data directory
    dset_name, opts = set_dataset_name(config)
    if hasattr(config, 'bal_sampling') and config.bal_sampling:
        dset_name = f"{dset_name}_bal"
    else:
        config.bal_sampling = False
    if config.bpe:
        dset_name = f"{dset_name}_bpe"
    if random_sample:
        dset_name = f"{dset_name}_N{config.num_sample}"
    if config.out_dir is not None and config.force_name:
        config.out_dir = os.path.dirname(config.out_dir)
    else:
        config.out_dir = os.path.join(base_dir, "data", dset_name)

    out_dir = os.path.join(base_dir, "data", dset_name)
    os.makedirs(out_dir, exist_ok=True)
    print("dataset dir:", out_dir)

    # generate raw pairs
    pairs = generate_aln(opts, config.seq_len, config.npair, config.gap_penalty, config.nthreads)
    if config.exhaustive:
        config.npair = len(pairs)
        shuffle(pairs)

    ntrain = int(config.npair*0.9)
    nval = int(ntrain*0.05)
    train_data = pairs[:ntrain]
    test_data = pairs[ntrain:]
    data = dict(
        train=train_data[nval:],
        val=train_data[:nval],
        test=test_data
    )

    # optionally balance or subsample
    if config.bal_sampling:
        sampled_data = sample_train_balanced(data, config)
        data['train'] = sampled_data
    elif hasattr(config, 'num_sample'):
        sampled_data = np.random.choice(data['train'], size=config.num_sample, replace=False)
        data['train'] = sampled_data

    # save jsons
    for split, da in data.items():
        raw_fn = os.path.join(out_dir, f"{split}.json")
        print(f"saving raw sequences into {raw_fn}")
        with open(raw_fn, "w") as f:
            json.dump(da, f, indent=2)

    # save txts
    for split, da in data.items():
        txt_path = os.path.join(out_dir, f"{split}.txt")
        write_scratchpad_simple(txt_path, da)

    # vocab (char tokenizer by default)
    all_text = ''.join(open(os.path.join(out_dir, f"{split}.txt")).read() for split in ['train','val','test'])
    chars = sorted(list(set(all_text)))
    vocab_size = len(chars)
    print("all unique characters:", ''.join(chars))
    print(f"vocab size: {vocab_size:,}")

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    # save meta.pkl
    meta = {
        'vocab_size': vocab_size,
        'stoi': stoi,
        'itos': itos,
        'opts': opts,
        'seq_len': config.seq_len
    }
    with open(os.path.join(out_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
