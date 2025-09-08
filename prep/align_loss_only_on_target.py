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

from utils.sequence import generate_aln, process_aln, encode_aln, get_loss_mask
from configurator import resolve_config_from_cli


def set_dataset_name(config):
    opts = "".join(
        k for k, v in zip(
            "rejbv", 
            [config.reverse, config.exhaustive, config.joint, config.pad_between, config.varying_len]
        ) if v
    )
    return f"align{config.seq_len}{opts}_loot", opts

def make_align_test_prompt(item):
    return f"${item['seq1']},{item['seq2']}>"

def make_align_test_label(item, pad_len=None):
    if pad_len is not None:
        return f"{item['aln1'].ljust(pad_len, 'N')},{item['aln2'].ljust(pad_len, 'N')}"
    return f"{item['aln1']},{item['aln2']}"

def make_align_prompt(item, pad_len=None):
    return f"${item['seq1']},{item['seq2']}>{make_align_test_label(item, pad_len)}$"

def write_align_text(file_path, data, pad_len=None):
    print(f"writing alignment to {file_path}")
    with open(file_path, "w") as f:
        for item in data:
            f.write(f"{make_align_prompt(item, pad_len)}\n")


if __name__ == "__main__":
    config = resolve_config_from_cli()
    print(OmegaConf.to_yaml(config))

    # make data directory
    dset_name, opts = set_dataset_name(config)
    if config.out_dir is not None and config.force_name:
        config.out_dir = os.path.dirname(config.out_dir)
    else:
        config.out_dir = os.path.join("data", dset_name)

    os.makedirs(config.out_dir, exist_ok=True)
    print("dataset dir:", config.out_dir)

    pad_len = None
    if config.pad_between:
        pad_len = 2*config.seq_len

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

        for split, da in data.items():
            txt_path = os.path.join(config.out_dir, f"{split}.txt")
            write_align_text(txt_path, da, pad_len)

    # make train.pkl & val.pkl
    dataset = {"train": None, "val": None}
    for split in dataset.keys():
        with open(os.path.join(config.out_dir, f"{split}.txt"), "r") as f:
            dataset[split] = f.readlines()

    max_seq_len = max([max([len(txt) for txt in dataset[split]]) for split in dataset.keys()])
    print("maximum sequence length:", max_seq_len)

    for split in dataset.keys():
        data = dataset[split]
        # pad with space (' ') outside delimiter, for now. May change in the future
        data = [txt.replace('\n', '').ljust(max_seq_len, ' ') for txt in data]
        dataset[split] = data
    
    # get all the unique characters that occur in this text
    cat = ''.join(''.join(dataset[split]) for split in dataset.keys())
    chars = sorted(list(set(cat)))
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
        split_data = []
        data = dataset[split]
        for d in data:
            encoding = encode(d)
            mask = get_loss_mask(encoding, stoi, aln_tok='>', delim_tok='$')
            split_data.append(dict(
                text=np.array(encoding, dtype=np.uint16), 
                mask=np.array(mask, dtype=np.uint16)
            ))

        filename = os.path.join(config.out_dir, f"{split}.pkl")
        with open(filename, "wb") as f:
            pickle.dump(split_data, f)
        f.close()

    # make test.pkl
    test_raw = json.load(open(os.path.join(config.out_dir, 'test.json')))

    test_data = []
    for item in test_raw:
        inp = make_align_test_prompt(item)
        prompt_len = len(inp)
        tgt = make_align_test_label(item, pad_len)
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
        'tok_len': max_seq_len,
        'opts': opts,
        'seq_len': config.seq_len
    }
    print(f"metadata\n{meta}")
    with open(os.path.join(config.out_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
