import os
import re
import numpy as np

import torch
import torch.nn.functional as F


class DataFetcher:
    def __init__(self, data_dir, split, block_size, batch_size, encoder, device=None):
        with open(os.path.join(data_dir, f"{split}.txt"), "r") as f:
            self.data = f.read()
        self.data = np.array(encoder(self.data), dtype=np.uint64)
        
        self.block_size = block_size
        self.batch_size = batch_size
        self.len_data = len(self.data)
        self.device = device
    
    def get_batch(self):
        ix = torch.randint(self.len_data - self.block_size, (self.batch_size,))
        x = torch.stack([torch.from_numpy((self.data[i:i+self.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((self.data[i+1:i+1+self.block_size]).astype(np.int64)) for i in ix])

        x = x.pin_memory().to(self.device, non_blocking=True) if "cuda" in self.device else x.to(self.device)
        y = y.pin_memory().to(self.device, non_blocking=True) if "cuda" in self.device else y.to(self.device)
        return x, y


class ListModGenDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, split, encoder, device=None):
        super().__init__()

        is_cot = "cot" in data_dir

        # io format
        if not is_cot:
            with open(os.path.join(data_dir, f"{split}.txt"), "r") as f:
                self.data = f.readlines()
            self.target = [d.split("=")[-1].strip() for d in self.data]
            self.data = [np.array(encoder(f"{d.split('=')[0]} ="), dtype=np.uint16) for d in self.data]
        # cot format
        else:
            with open(os.path.join(data_dir, f"{split}.txt"), "r") as f:
                self.data = f.read().split("\n\n")
            self.target = [d.split(".\n")[-1].strip() for d in self.data]
            self.data = [np.array(encoder(f"{d.split('Target:\n')[0]}Target:\n")) for d in self.data]

        # self.ops = [d.split(".")[0] for d in self.data]
        # self.steps = [d.split(".")[-1].strip().split('>')[1:] for d in self.data]
        # self.target = [d.split(">")[-1].strip() for d in self.data]
        # self.data = [np.array(encoder(f"{d.split('>')[0].strip()}>"), dtype=np.uint16) for d in self.data]

        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        strt = torch.from_numpy(self.data[idx].astype(np.int64))
        tgt = np.array(self.target[idx])
        # op = np.array(self.ops[idx])
        # step = np.array(self.steps[idx])

        strt = strt.pin_memory().to(self.device, non_blocking=True) if 'cuda' in self.device else strt.to(self.device)
        return strt, tgt

def parse_ops(s):
    """
    Parse a string containing one or more [flag, idx] entries.
    
    Examples:
        "[n, 0]"                             → [("n", 0)]
        "[[n, 0], [i, 1], [d, 3]]"           → [("n", 0), ("i", 1), ("d", 3)]
        "  [i,2],[d,5] "                     → [("i", 2), ("d", 5)]
    
    It uses a regex to find all occurrences of [<letters>, <number>].
    """
    pattern = re.compile(r'\[\s*([A-Za-z]+)\s*,\s*(\d+)\s*\]')
    matches = pattern.findall(s)
    if not matches:
        raise ValueError(f"No operations found in {s!r}")

    return [(flag, int(idx)) for flag, idx in matches]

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

def compute_acc(pred, target):
    acc = [float(p == t) for p, t in zip(pred, target)]
    return torch.Tensor(acc)