import os
import re
import numpy as np

import torch
import torch.nn.functional as F


def subset_sum(S, T):
    """
    Solves the Subset Sum problem using dynamic programming.

    Args:
        S (list): A list of non-negative integers.
        T (int): The target sum.

    Returns:
        bool: True if a subset with the target sum exists, False otherwise.
        
    """
    n = len(S)
    
    # dp[i][j] will be True if a subset of S[0...i-1] sums to j
    dp = [[False] * (T + 1) for _ in range(n + 1)]

    # Base case: A sum of 0 is always possible with an empty subset
    for i in range(n + 1):
        dp[i][0] = True

    # Fill the DP table
    for i in range(1, n + 1):
        for j in range(1, T + 1):
            current_element = S[i - 1]

            # Case 1: The current element is greater than the current sum 'j'
            # We cannot include it, so the result is the same as without it.
            if j < current_element:
                dp[i][j] = dp[i-1][j]
            # Case 2: We can either exclude or include the current element.
            else:
                # dp[i-1][j] -> Exclude the current element
                # dp[i-1][j - current_element] -> Include the current element
                dp[i][j] = dp[i-1][j] or dp[i-1][j - current_element]

    # tabular = [["O" if el else "X" for el in row] for row in dp]
    # tabular = str(dp).replace("True", "O").replace("False", "X")

    # Return the final answer
    return dp, dp[n][T]

def subset_sum_v2(S, T):
    """
    Solves the Subset Sum problem using a dynamic programming table filled with integers.

    Each cell dp[i][j] stores the maximum possible subset sum that is less than
    or equal to j, using only the first i elements from the set S.

    Args:
        S (list): A list of non-negative integers.
        T (int): The target sum.

    Returns:
        tuple: A tuple containing:
            - dp (list of lists): The integer-filled DP table.
            - result (bool): True if a subset with the target sum exists, False otherwise.
    """
    n = len(S)
    
    # dp[i][j] will store the max subset sum <= j using elements from S[0...i-1]
    dp = [[0] * (T + 1) for _ in range(n + 1)]

    # Base case is implicitly handled as dp[i][0] will remain 0 for all i.

    # Fill the DP table
    for i in range(1, n + 1):
        current_element = S[i - 1]
        for j in range(1, T + 1):
            
            # This is the best sum we can make without the current element.
            sum_without_current = dp[i-1][j]

            # If the current element is too large, we can't include it.
            if j < current_element:
                dp[i][j] = sum_without_current
            
            # Otherwise, we decide whether to include it or not.
            else:
                # This is the best sum we can make if we *do* include the current element.
                sum_with_current = current_element + dp[i-1][j - current_element]
                
                # dp[i][j] becomes the best possible sum (the maximum of the two options).
                dp[i][j] = max(sum_without_current, sum_with_current)

    # The final answer is True if the value in the bottom-right cell equals the target.
    result = (dp[n][T] == T)

    return dp, result

# # --- Example Usage ---
# arr = [2, 1, 3, 7, 9]
# sum_value = 6
# arr = [3, 34, 4, 12, 5, 2]
# sum_value = 68

# S = [3, 5, 6, 8]
# T = 11

# table, exists = subset_sum_v2(S, T)

# # Print the results
# print(f"Set: {S}, Target: {T}\n")
# print("Completed Integer DP Table:")
# for i, row in enumerate(table):
#     element = f"{{{S[i-1]}}}" if i > 0 else "{}"
#     print(f"Row for {element:<4}: {row}")

# print(f"\nDoes a subset with sum {T} exist? {exists}")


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