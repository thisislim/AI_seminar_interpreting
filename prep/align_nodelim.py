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

from utils.sequence import generate_aln, sample_train_balanced
from configurator import resolve_config_from_cli


def set_dataset_name(config):
    opts = "".join(
        k for k, v in zip(
            "rejbv", 
            [config.reverse, config.exhaustive, config.joint, config.pad_between, config.varying_len]
        ) if v
    )
    return f"align{config.seq_len}{opts}_nodelim", opts

def make_align_test_prompt_nodelim(item):
    return f"{item['seq1']},{item['seq2']}>"

def make_align_test_label(item, reverse=False, pad_len=None):
    aln1, aln2 = item['aln1'], item['aln2']
    if reverse:
        aln1, aln2 = aln1[::-1], aln2[::-1]
    if pad_len is not None:
        return f"{aln1.ljust(pad_len, 'N')},{aln2.ljust(pad_len, 'N')}"
    return f"{aln1},{aln2}"

def make_align_prompt_nodelim(item, reverse=False, pad_len=None):
    return f"{item['seq1']},{item['seq2']}>{make_align_test_label(item, reverse, pad_len)}"

def write_align_text(file_path, data, reverse=False, pad_len=None):
    print(f"writing alignment to {file_path}")
    with open(file_path, "w") as f:
        for item in data:
            f.write(f"{make_align_prompt_nodelim(item, reverse, pad_len)}\n")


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

    pad_len = None
    if config.pad_between:
        pad_len = 2*config.seq_len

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

        # sample sequence randomly if True
        if config.bal_sampling:
            sampled_data = sample_train_balanced(data, config)
            data['train'] = sampled_data
        elif not config.bal_sampling and random_sample:
            sampled_data = np.random.choice(data['train'], size=config.num_sample, replace=False)
            data['train'] = sampled_data

        for split, da in data.items():
            txt_path = os.path.join(config.out_dir, f"{split}.txt")
            write_align_text(txt_path, da, config.reverse, pad_len)

    # make train.pkl & val.pkl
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

    # make test.pkl
    test_raw = json.load(open(os.path.join(config.out_dir, 'test.json')))

    test_data = []
    for item in test_raw:
        inp = make_align_test_prompt_nodelim(item)
        prompt_len = len(inp)
        tgt = make_align_test_label(item, config.reverse, pad_len)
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
