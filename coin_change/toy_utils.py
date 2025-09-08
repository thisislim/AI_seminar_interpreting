import os
import re
import numpy as np

import torch
import torch.nn.functional as F


def solve_coin_change(coins, amount):
    """
    Solves the coin change problem using dynamic programming.

    This function calculates the minimum number of coins required to make a specific
    amount. It uses a bottom-up approach, building a table of solutions for
    all amounts from 0 to the target amount.

    Args:
        coins (list[int]): A list of available coin denominations.
        amount (int): The target amount to make change for.

    Returns:
        tuple: A tuple containing:
            - dp_table (list[int]): The dynamic programming table where dp_table[i]
              stores the minimum coins for amount i. 'inf' is represented by amount + 1.
            - result (int): The minimum number of coins required to make the amount.
              Returns -1 if the amount cannot be made up by any combination of coins.
    """
    # Initialize the DP table.
    # We use 'amount + 1' as a stand-in for infinity, because the maximum number
    # of coins can never exceed the amount itself (if the smallest coin is 1).
    dp_table = [amount + 1] * (amount + 1)

    # Base case: 0 coins are needed to make an amount of 0.
    dp_table[0] = 0

    # Build the DP table for each amount from 1 up to the target amount.
    for i in range(1, amount + 1):
        # For each amount, check every available coin.
        for coin in coins:
            # If the current coin's value is less than or equal to the current amount,
            # it's a candidate for making change.
            if i - coin >= 0:
                # The number of coins for the current amount 'i' is the minimum of:
                # 1. Its current value in the dp_table.
                # 2. 1 (for the current coin) + the value for the remaining amount (i - coin).
                dp_table[i] = min(dp_table[i], 1 + dp_table[i - coin])

    # The final answer is the value at the last index of our DP table.
    result = dp_table[amount]

    # If the result is still our 'infinity' value, it means the amount
    # could not be formed by any combination of the coins.
    if result > amount:
        result = -1

    return dp_table, result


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


class SubsetSumGenDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, split, encoder, device=None):
        super().__init__()

        is_cot = "cot" in data_dir

        # io format
        if not is_cot:
            with open(os.path.join(data_dir, f"{split}.txt"), "r") as f:
                self.data = f.readlines()
            self.target = [d.split(">")[-1].strip() for d in self.data]
            self.tab = None
            self.data = [np.array(encoder(f"{d.split('>')[0]} >"), dtype=np.uint16) for d in self.data]
        # cot format
        else:
            with open(os.path.join(data_dir, f"{split}.txt"), "r") as f:
                self.data = f.read().split("\n\n")
            steps = [d.split("Target:\n")[-1].split(".\n") for d in self.data]
            self.target = [s[-1].strip() for s in steps]
            self.tab = [s[0].strip() for s in steps]
            self.data = [np.array(encoder(f"{d.split('Target:\n')[0]}Target:\n")) for d in self.data]

        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        strt = torch.from_numpy(self.data[idx].astype(np.int64))
        tgt = np.array(self.target[idx])

        strt = strt.pin_memory().to(self.device, non_blocking=True) if 'cuda' in self.device else strt.to(self.device)
        if self.tab is not None:
            tab = np.array(self.tab[idx])
            return strt, tgt, tab

        return strt, tgt, None

def collate_by_length(batch):
    grouped_batches = {}
    # Group samples by the length of the first tensor (start)
    for sample in batch:
        start, tgt, tab = sample
        length = len(start)

        if length not in grouped_batches:
            grouped_batches[length] = {"start": [], "tgt": [], "tab": []}

        grouped_batches[length]["start"].append(start)
        grouped_batches[length]["tgt"].append(tgt)
        grouped_batches[length]["tab"].append(tab)


    # Convert each group to tensors
    output_batches = []
    for length, group in grouped_batches.items():
        start_tensor = torch.stack(group["start"])  # Shape: [group_size, length]
        tgt_str = group["tgt"]      # Shape: [group_size,]
        tab_str = group["tab"]      # Shape: [group_size,]

        output_batches.append((start_tensor, tgt_str, tab_str))

    return output_batches

def compute_acc(pred, target):
    acc = [float(p == t) for p, t in zip(pred, target)]
    return torch.Tensor(acc)