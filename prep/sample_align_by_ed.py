"""
Prepare the DNA align dataset for character-level language modeling.
Save to train.bin, val.bin containing the ids, 
"""
import os
import json
import pickle
from random import shuffle

from tqdm import tqdm
import numpy as np
from omegaconf import OmegaConf
import Levenshtein

from utils.sequence import generate_aln
from configurator import resolve_config_from_cli


def set_dataset_name(config):
    opts = "".join(
        k for k, v in zip(
            "rejbv", 
            [config.reverse, config.exhaustive, config.joint, config.pad_between, config.varying_len]
        ) if v
    )
    return f"align{config.seq_len}{opts}", opts

def make_align_test_prompt(item):
    return f"${item['seq1']},{item['seq2']}>"

def make_align_test_label(item, reverse=False, pad_len=None):
    aln1, aln2 = item['aln1'], item['aln2']
    if reverse:
        aln1, aln2 = aln1[::-1], aln2[::-1]
    if pad_len is not None:
        return f"{aln1.ljust(pad_len, 'N')},{aln2.ljust(pad_len, 'N')}"
    return f"{aln1},{aln2}"

def make_align_prompt(item, reverse=False, pad_len=None):
    return f"${item['seq1']},{item['seq2']}>{make_align_test_label(item, reverse, pad_len)}$"

def write_align_text(file_path, data, reverse=False, pad_len=None):
    print(f"writing alignment to {file_path}")
    with open(file_path, "w") as f:
        for item in data:
            f.write(f"{make_align_prompt(item, reverse, pad_len)}\n")


if __name__ == "__main__":
    config = resolve_config_from_cli()
    print(OmegaConf.to_yaml(config))

    # ensure to sample non-redundant sequences
    random_sample = hasattr(config, 'num_sample') and config.exhaustive

    # make data directory
    dset_name, opts = set_dataset_name(config)
    dset_name = f'{dset_name}_edit_sampled'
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

        # sample data by edit distance
        data_ed, hist = {}, {}
        for item in data['train']:
            ed = Levenshtein.distance(item['seq1'], item['seq2'])
            if ed not in hist.keys():
                hist[ed] = 0
            hist[ed] += 1

            if ed not in data_ed.keys():
                data_ed[ed] = []
            data_ed[ed].append(item)

        hist = {k: v for k, v in sorted(hist.items(), key=lambda item: item[1])} # sort by num samples
        num_sample_per_ed = hist[list(hist.keys())[-4]] # pick 4th largest number in hist
        sampled_data = []
        for ed in data_ed:
            sampled_data_ed = np.random.choice(data_ed[ed], size=min(hist[ed], num_sample_per_ed), replace=False)
            sampled_data += list(sampled_data_ed)
            print(f"ED={ed} #data: {len(sampled_data_ed)}")

        print(f"number of total sampled data are {len(sampled_data)}")
        shuffle(sampled_data)
        data['train'] = sampled_data

        for split, da in data.items():
            txt_path = os.path.join(config.out_dir, f"{split}.txt")
            write_align_text(txt_path, da, config.reverse, pad_len)

    # make train.pkl & val.pkl
    dataset = {"train": None, "val": None}
    for split in dataset.keys():
        with open(os.path.join(config.out_dir, f"{split}.txt"), "r") as f:
            dataset[split] = f.read()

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
        inp = make_align_test_prompt(item)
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
