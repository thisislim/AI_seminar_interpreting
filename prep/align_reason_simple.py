"""
Prepare the DNA align dataset for character-level language modeling.
Save to train.bin, val.bin containing the ids, 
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
    return f"align{config.seq_len}{opts}_reason_simple", opts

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

def trace_matrix_to_dag(trace_matrix):
    rows, cols = len(trace_matrix), len(trace_matrix[0])
    dag = [[0 for _ in range(cols)] for _ in range(rows)]

    for c in range(1, cols):
        dag[0][c] = 4

    for r in range(1, rows):
        dag[r][0] = 1

    for r in range(1, rows):
        for c in range(1, cols):
            trace = trace_matrix[r][c]
            directions = 0

            if trace is None:
                continue

            if trace & 1 or trace & 8:  # Left
                directions += 4
            if trace & 2:  # Diagonal
                directions += 2
            if trace & 4 or trace & 16:  # Top
                directions += 1
            
            dag[r][c] = directions
    
    return dag

def make_single_scratchpad_simple(s1, s2, M, D):
    i, j = len(s1), len(s2)
    aligned_s1 = ""
    aligned_s2 = ""
    trace_lines = []

    while not (i == 0 and j == 0):
        direction = D[i][j]

        if direction & 4:  # left
            aligned_s1 = '-' + aligned_s1
            aligned_s2 = s2[j - 1] + aligned_s2
            trace_lines.append(f"D[{i},{j}]={direction:03b}: {aligned_s1}, {aligned_s2}")
            j -= 1

        elif direction & 2:  # diagonal
            aligned_s1 = s1[i - 1] + aligned_s1
            aligned_s2 = s2[j - 1] + aligned_s2
            trace_lines.append(f"D[{i},{j}]={direction:03b}: {aligned_s1}, {aligned_s2}")
            i -= 1
            j -= 1

        elif direction & 1:  # top
            aligned_s1 = s1[i - 1] + aligned_s1
            aligned_s2 = '-' + aligned_s2
            trace_lines.append(f"D[{i},{j}]={direction:03b}: {aligned_s1}, {aligned_s2}")
            i -= 1

        else:
            raise ValueError(f"Invalid direction at D[{i}][{j}] = {direction:03b}")

    trace_lines.append(f"D[0,0]={D[0][0]:03b} .")

    M = [[int(e) for e in row] for row in M]
    def format_D_matrix(D):
        D = [[f"{e:03b}" for e in row] for row in D]
        rows = [f"[{', '.join(row)}]" for row in D]
        return f"[{', '.join(rows)}]"


    final_output = f"Input:\n{s1}, {s2}\nTarget:\n"
    final_output += f"M={M}\nD={format_D_matrix(D)}\n"
    final_output += "\n".join(trace_lines) + f"\n{aligned_s1}, {aligned_s2}"
    return final_output

def make_test_prompt_scratchpad_simple(item):
    return f"Input:\n{item['seq1']}, {item['seq2']}\nTarget:\n"

def make_test_label_scratchpad_simple(item):
    return f"{item['aln1']}, {item['aln2']}"

def write_scratchpad_simple(file_path, data):
    print(f"make & write scratchpad_simple to {file_path}")
    with open(file_path, "w") as f:
        for item in data:
            score_matrix, trace_matrix = get_matrices(item['seq1'], item['seq2'])
            prompt = make_single_scratchpad_simple(
                item['seq1'], item['seq2'],
                score_matrix,
                trace_matrix_to_dag(trace_matrix)
            )
            f.write(f"{prompt}\n")

def write_align_text(file_path, data):
    print(f"writing alignment to {file_path}")
    with open(file_path, "w") as f:
        for item in data:
            f.write(f"${item['seq1']},{item['seq2']}>{item['aln1']},{item['aln2']}$\n")


if __name__ == "__main__":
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
        config.out_dir = os.path.join("data", dset_name)

    os.makedirs(config.out_dir, exist_ok=True)
    print("dataset dir:", config.out_dir)

    train_txt_exists = os.path.exists(os.path.join(config.out_dir, "train.txt"))
    val_txt_exists = os.path.exists(os.path.join(config.out_dir, "val.txt"))
    test_json_exists = os.path.exists(os.path.join(config.out_dir, 'test.json'))

    if not (train_txt_exists and val_txt_exists and test_json_exists):
        train_json_exists = os.path.exists(os.path.join(config.out_dir, "train.json"))
        val_json_exists = os.path.exists(os.path.join(config.out_dir, "val.json"))
        if train_json_exists and val_json_exists and test_json_exists:
            train_data = json.load(open(os.path.join(config.out_dir, "train.json")))
            val_data = json.load(open(os.path.join(config.out_dir, "val.json")))
            data = dict(train=train_data, val=val_data)
        else:
            # generate sequence with given seq_len & npair
            pairs = generate_aln(opts, config.seq_len, config.npair, config.gap_penalty, config.nthreads)
            if config.exhaustive:
                config.npair = len(pairs)
                shuffle(pairs)
            ntrain = int(config.npair*0.9)
            train_data = pairs[:ntrain]
            test_data = pairs[ntrain:]
            nval = int(ntrain*0.05)
            data = dict(val=train_data[:nval], train=train_data[nval:], test=test_data)
             # save raw data to json file
            if config.save_json:
                for split, raw_d in data.items():
                    raw_fn = os.path.join(config.out_dir, f"{split}.json")
                    print(f"saving raw sequences into {raw_fn}")
                    with open(raw_fn, "w") as f:
                        json.dump(raw_d, f, indent=2)
            data = dict(train=data['train'], val=data['val'])

        if config.bal_sampling:
            sampled_data = sample_train_balanced(data, config)
            data['train'] = sampled_data
        elif not config.bal_sampling and random_sample:
            sampled_data = np.random.choice(data['train'], size=config.num_sample, replace=False)
            data['train'] = sampled_data

        for split, da in data.items():
            txt_path = os.path.join(config.out_dir, f"{split}.txt")
            write_scratchpad_simple(txt_path, da)

    # make train pkl file
    dataset = {"train": None, "val": None}
    for split in dataset.keys():
        with open(os.path.join(config.out_dir, f"{split}.txt"), "r") as f:
            dataset[split] = f.read()

    if config.bpe:
        import tiktoken
        print("using GPT2 BPE tokenizer")
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)
        vocab_size = enc.n_vocab
        stoi = itos = "gpt2"
    else:
        print("using char-tokenizer")
        # get all the unique characters that occur in this text
        chars = sorted(list(set(''.join(dataset[split] for split in dataset.keys()))))
        vocab_size = len(chars)
        print("all the unique characters:", ''.join(chars))
        print(f"vocab size: {vocab_size:,}")

        # create a mapping from characters to integers
        stoi = { ch:i for i,ch in enumerate(chars) }
        itos = { i:ch for i,ch in enumerate(chars) }
        def encode(s):
            return [stoi[c] for c in s] # encoder: take a string, output a list of integers
        def decode(l):
            return ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

    # export to pkl files
    for split in dataset.keys():
        data = dataset[split]
        encoding = encode(data)
        encoding = np.array(encoding, dtype=np.uint16)

        filename = os.path.join(config.out_dir, f"{split}.pkl")
        with open(filename, "wb") as f:
            pickle.dump(encoding, f)
        f.close()

    # make val.pkl
    test_raw = json.load(open(os.path.join(config.out_dir, 'test.json')))

    test_data = []
    for item in test_raw:
        inp = make_test_prompt_scratchpad_simple(item)
        tgt = make_test_label_scratchpad_simple(item)
        datapoint = dict(
            input=np.array(encode(inp), dtype=np.uint16),
            target=np.array(tgt),
            score=np.array(item['score'], dtype=np.float16)
        )
        test_data.append(datapoint)

    # export to pkl files
    filename = os.path.join(config.out_dir, 'test.pkl')
    with open(filename, 'wb') as f:
        pickle.dump(test_data, f)

    # save the meta information as well
    meta = {
        'vocab_size': vocab_size,
        'stoi': stoi,
        'itos': itos,
        # 'tok_len': max_len,
        'opts': opts,
        'seq_len': config.seq_len
    }
    print(f"metadata\n{meta}")
    with open(os.path.join(config.out_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
