"""
Prepare the DNA align dataset for character-level language modeling.
Save to train.bin, val.bin containing the ids, 
"""
import os
import pickle
import requests

import numpy as np
from omegaconf import OmegaConf

from configurator import resolve_config_from_cli


if __name__ == "__main__":
    config = resolve_config_from_cli()
    if not hasattr(config, 'bpe'):
        config.bpe = False
    print(OmegaConf.to_yaml(config))

    # download the tiny shakespeare dataset
    text_file_path = os.path.join('data', 'shakespeare_char.txt')
    if not os.path.exists(text_file_path):
        data_url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        with open(text_file_path, 'w') as f:
            f.write(requests.get(data_url).text)

    # make data dir
    prefix = "shakespeare_mix" if not config.bpe else "shakespeare_mix_bpe"
    dset_name = f"{prefix}_{config.align_dataset}_{config.reason_dataset}"
    out_dir = os.path.join('data', dset_name)
    os.makedirs(out_dir, exist_ok=True)
    print("dataset dir:", out_dir)

    train_txt_exists = os.path.exists(os.path.join(out_dir, "train.txt"))
    val_txt_exists = os.path.exists(os.path.join(out_dir, "val.txt"))

    if not (train_txt_exists and val_txt_exists):
        # open text & align data files to mix
        with open(text_file_path, 'r') as f:
            data_text = f.read()
        n_tokens_text = len(data_text)
        print(f'shakespeare #tokens {n_tokens_text}')

        data_dict = {'train':{}, 'val':{}}
        for split in data_dict.keys():
            with open(os.path.join('data', config.align_dataset, f'{split}.txt'), 'r') as aln_handle:
                data_aln = aln_handle.readlines()
            data_dict[split]['aln'] = data_aln
            print(f"align {split} #tokens {len(''.join(data_aln))}")

            with open(os.path.join('data', config.reason_dataset, f'{split}.txt'), 'r') as rsn_handle:
                data_rsn = rsn_handle.read()
            data_dict[split]['rsn'] = data_rsn
            print(f"scratchpad {split} #tokens {len(data_rsn)}")

        # data_text + ''.join([split['aln']+split['rsn'] for split in data_dict.values()])

        data_text_train = data_text[:int(n_tokens_text*0.9)]
        data_text_val = data_text[int(n_tokens_text*0.9):]

        num_chunks = None
        n_aln_per_chunk = None
        n_rsn_per_chunk = None
        n_txt_per_chunk = 72
        for split in data_dict.keys():
            data_text = data_text if split == 'train' else data_text_val

            data_text_lines = data_text.split('\n\n')[:-1]
            data_text_lines = [txt+'\n\n' for txt in data_text_lines]

            data_aln_lines = data_dict[split]['aln']

            data_rsn_lines = data_dict[split]['rsn'].split('Input:\n')[1:]
            data_rsn_lines = ['Input:\n' + s for s in data_rsn_lines]

            print(f"{split}")
            print("#dialogues:", len(data_text_lines))
            print("#align:", len(data_aln_lines))
            print("#align reason:", len(data_rsn_lines))

            # print(data_text_lines[0])
            # print(data_aln_lines[0])
            # print(data_rsn_lines[0])
            # print(data_text_lines[-1])
            # print(data_aln_lines[-1])
            # print(data_rsn_lines[-1])

            num_chunks = len(data_text_lines)//n_txt_per_chunk
            n_aln_per_chunk = len(data_aln_lines)//num_chunks if n_aln_per_chunk is None else n_aln_per_chunk
            n_rsn_per_chunk = len(data_rsn_lines)//num_chunks if n_rsn_per_chunk is None else n_rsn_per_chunk

            print(f"#chunks: {num_chunks} #align/chunk {n_aln_per_chunk} #reason/chunk {n_rsn_per_chunk}")

            data_mixed = ''
            for i in range(num_chunks):
                data_mixed += ''.join(data_text_lines[i*n_txt_per_chunk:(i+1)*n_txt_per_chunk])
                data_mixed += ''.join(data_aln_lines[i*n_aln_per_chunk:(i+1)*n_aln_per_chunk]) + '\n'
                data_mixed += ''.join(data_rsn_lines[i*n_rsn_per_chunk:(i+1)*n_rsn_per_chunk]) + '\n'
                if i == (num_chunks - 1):
                    data_mixed += ''.join(data_text_lines[(i+1)*n_txt_per_chunk:])
                    data_mixed += ''.join(data_aln_lines[(i+1)*n_aln_per_chunk:]) + '\n'
                    data_mixed += ''.join(data_rsn_lines[(i+1)*n_rsn_per_chunk:])

            file_path = os.path.join(out_dir, f'{split}.txt')
            print(f"writing alignment to {file_path}")
            with open(file_path, "w") as f:
                f.write(data_mixed)

    # make train.pkl & val.pkl
    dataset = {"train": None, "val": None}
    for split in dataset.keys():
        with open(os.path.join(out_dir, f"{split}.txt"), "r") as f:
            dataset[split] = f.read()

    if config.bpe:
        print("using GPT2 BPE tokenizer")
        import tiktoken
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

        filename = os.path.join(out_dir, f"{split}.pkl")
        with open(filename, "wb") as f:
            pickle.dump(encoding, f)
        f.close()

    # just copy test.pkl from reason_dataset
    with open(os.path.join('data', config.reason_dataset, 'test.pkl'), 'rb') as f:
        test_data = pickle.load(f)
    
    test_fpath = os.path.join(out_dir, 'test.pkl')
    with open(test_fpath, 'wb') as g:
        pickle.dump(test_data, g)

    # save the meta information as well
    meta = {
        'vocab_size': vocab_size,
        'stoi': stoi,
        'itos': itos,
    }

    # print(f"metadata\n{meta}")
    with open(os.path.join(out_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
