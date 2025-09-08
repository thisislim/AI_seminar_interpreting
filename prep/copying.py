"""
Prepare the DNA copying dataset for character-level language modeling.
Save to train.bin, val.bin containing the ids, 
"""
import os
import argparse
import pickle
from multiprocessing import Pool
import json

from tqdm import tqdm
import numpy as np
from omegaconf import OmegaConf

from configurator import resolve_config_from_cli
from utils.sequence import generate_seq, encode_copy, pad, get_loss_mask


if __name__ == "__main__":
    config = resolve_config_from_cli()
    print(OmegaConf.to_yaml(config))

    if hasattr(config, 'nthreads'):
        def wrap(null):
            return generate_seq(config.seq_len)
        with Pool(config.nthreads) as p:
            pairs = p.map(wrap, tqdm(range(0, config.npair), desc='generate sequence pairs'))
    else:
        pairs = [generate_seq(config.seq_len) for _ in tqdm(range(0, config.npair), desc='generate sequence pairs')]

    vocab = json.load(open(config.vocab_path, encoding='utf-8'))

    # validate all the unique characters are in the vocab
    M = max(20, int(1e-2*config.npair))
    cat = "".join([pa[0] for pa in pairs[:M]])
    chars = sorted(list(set(cat)))
    assert bool(sum([float(ch in vocab.keys()) for ch in chars]) / len(chars))
    print("all the unique characters:", ''.join(chars))

    config.outdir = os.path.dirname(config.outdir)
    if not os.path.exists(config.outdir):
        os.makedirs(config.outdir)
    # save list of dict to json file
    if config.save_raw:
        raw_fn = os.path.join(config.outdir, "raw.json")
        print(f"saving raw sequences into {raw_fn}")
        with open(raw_fn, "w") as f:
            json.dump(pairs, f, indent=2)

    # tokenize and encode sequences
    # multiprocess available later when data size get larger
    encodings = [encode_copy(line, vocab) for line in pairs]
    
    # pad with [PAD] tokens
    max_len = max([len(line) for line in encodings])
    encodings = pad(encodings, max_len, vocab["[PAD]"])

    # get masks for target labels
    tgt_masks = [get_loss_mask(ids, vocab) for ids in encodings]

    # create the train and test splits
    ntrain = int(config.npair*0.9)
    tokenized = dict()
    tokenized["train"] = {
        "input": np.array(encodings[:ntrain], dtype=np.uint16), 
        "mask": np.array(tgt_masks[:ntrain], dtype=np.uint16)
    }
    tokenized["val"] = {
        "input":  np.array(encodings[ntrain:], dtype=np.uint16), 
        "mask": np.array(tgt_masks[ntrain:], dtype=np.uint16)
    }

    # export to bin files
    for split, dset in tokenized.items():
        nseq, lseq = len(dset), max_len
        filename = os.path.join(config.outdir, f"{split}.pkl")
        with open(filename, "wb") as f:
            pickle.dump(tokenized[split], f)
        f.close()

    # do not shard for now. enable sharding when data size get larger.
    # def shard(target, num_shards, index):
    #     if not 0 <= index < num_shards:
    #         raise ValueError("index should be in [0, num_shards-1]")
    #     div = len(target) // num_shards
    #     mod = len(target) % num_shards
    #     start = div * index + min(index, mod)
    #     end = start + div + (1 if index < mod else 0)
    #     return target[start:end]

    # for split, dset in tokenized.items():
    #     arr_len = len(dset)
    #     filename = os.path.join(os.path.dirname(__file__), f"{split}.bin")
    #     dtype = np.uint16
    #     arr = np.memmap(filename, dtype=dtype, mode="w+", shape=(arr_len,))
    #     total_batches = 4

    #     idx = 0
    #     for batch_idx in tqdm(range(total_batches), desc=f"writing {filename}"):
    #         batch = np.array(shard(dset, num_shards=total_batches, index=batch_idx))
    #         arr[idx : idx + len(batch)] = batch
    #         idx += len(batch)
    #     arr.flush()

    # save the meta information as well
    meta = {
        'vocab_size': len(vocab),
        'stoi': vocab,
        'itos': {v:k for k, v in vocab.items()},
        'tok_len': max_len
    }
    with open(os.path.join(config.outdir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)

    # length of dataset in characters: git 
    # all the unique characters:
    # ACGT
    # vocab size: 4
    # train has - tokens
    # val has - tokens

