import os
import pickle
import json
import warnings
import random

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", module="Bio.pairwise2")
from Bio import pairwise2

from utils.sequence import transform, extract_alignment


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

def parse_scratchpad_sections_from_tokens(token_chunk, encoder):
    """
    Args:
        token_chunk (List[int]): tokenized one example
        encoder (str -> List[int]): encoder function (e.g. [stoi[c] for c in s])

    Returns:
        Dict[str, List[int]]: each key is section name, value is token ID list
    """

    def find_subseq(tokens, subseq):
        """Returns first index of subseq in tokens"""
        for i in range(len(tokens) - len(subseq) + 1):
            if tokens[i:i + len(subseq)] == subseq:
                return i
        return -1

    # Section markers
    input_tok = encoder("Input:\n")
    target_tok = encoder("Target:\n")
    m_tok = encoder("M=[[")
    d_tok = encoder("D=[[")
    trace_tok = encoder("D[")
    newline_tok = encoder('\n')[0]  # assume single token for newline

    # 1. locate boundaries
    i_input = find_subseq(token_chunk, input_tok)
    i_target = find_subseq(token_chunk, target_tok)
    i_matrix = find_subseq(token_chunk, m_tok)
    i_dag = find_subseq(token_chunk, d_tok)
    i_trace = find_subseq(token_chunk, trace_tok)

    if -1 in [i_input, i_target, i_matrix, i_dag, i_trace]:
        raise ValueError("Some section markers are missing")

    # 2. locate section ends
    i_matrix_end = i_dag      # Matrix ends where DAG starts
    i_dag_end = i_trace       # DAG ends where tracing begins

    # 3. tracing ends before output (assumed to be on final line)
    trace_section = token_chunk[i_trace:]
    trace_end = len(trace_section)

    newline_count = 0
    for j in range(len(trace_section) - 1, -1, -1):
        if trace_section[j] == newline_tok:
            newline_count += 1
            if newline_count == 2:
                trace_end = j + 1  # include second-to-last newline
                break

    i_trace_end = i_trace + trace_end
    output_ids = token_chunk[i_trace_end:]

    return {
        "input_ids": token_chunk[i_input : i_target + len(target_tok)],
        "matrix_ids": token_chunk[i_matrix: i_matrix_end],
        "dag_ids": token_chunk[i_dag: i_dag_end],
        "trace_ids": token_chunk[i_trace: i_trace_end],
        "output_ids": output_ids
    }

class ScratchStageDataset(torch.utils.data.Dataset): 
    def __init__(self, data_dir, split, encoder, device='cpu',
                 eval_iter=100, batch_size=4, stage_names=("i2m", "im2d", "imd2t", "imdt2o")):
        self.device = device
        self.data = []
        self.stage = None  

        # Total number of samples for evaluation
        N_eval_total = eval_iter * batch_size * 10
        num_stages = len(stage_names)

        # Load tokenized data
        path = os.path.join(data_dir, f"{split}.pkl")
        with open(path, "rb") as f:
            token_stream = list(pickle.load(f))

        marker = encoder("Input:\n")
        start_indices = self.find_input_indices(token_stream, marker)
        end_indices = start_indices[1:] + [len(token_stream)]

        # Group tokens by ngap count
        ngap_buckets = dict()

        for start, end in zip(start_indices, end_indices):
            token_chunk = token_stream[start:end]
            try:
                sec = parse_scratchpad_sections_from_tokens(token_chunk, encoder)
                output_ids = sec['output_ids']
                ngap_count = output_ids.count(encoder('-')) // 2

                # Organize entries by stage
                entry = {
                    'i2m': (sec['input_ids'], sec['matrix_ids']),
                    'im2d': (sec['input_ids'] + sec['matrix_ids'], sec['dag_ids']),
                    'imd2t': (sec['input_ids'] + sec['matrix_ids'] + sec['dag_ids'], sec['trace_ids']),
                    'imdt2o': (sec['input_ids'] + sec['matrix_ids'] + sec['dag_ids'] + sec['trace_ids'], output_ids),
                }

                # Add entry to corresponding ngap bucket
                if ngap_count not in ngap_buckets:
                    ngap_buckets[ngap_count] = []
                ngap_buckets[ngap_count].append(entry)

            except Exception:
                continue

        # Distribute samples evenly among stages and ngap groups
        self.data = []
        valid_ngaps = list(ngap_buckets.keys())
        num_ngaps = len(valid_ngaps)
        num_samples_per_ngap = N_eval_total // num_ngaps

        for ngap_count in valid_ngaps:
            entries = ngap_buckets[ngap_count]
            if not entries:
                print(f"[Warning] ngap={ngap_count} has no entries, skipping.")
                continue

            stage_buckets = {s: [] for s in stage_names}

            if len(entries) < num_samples_per_ngap:
                # If entries are insufficient, duplicate entries to meet the target
                extended_entries = []
                while len(extended_entries) < num_samples_per_ngap:
                    extended_entries.append(random.choice(entries))
                random.shuffle(extended_entries)

                # Distribute extended entries to stages
                for i, entry in enumerate(extended_entries):
                    stage = stage_names[i % num_stages]
                    stage_buckets[stage].append(entry)

            else:
                # If enough entries, distribute them to stages
                random.shuffle(entries)
                used = 0
                for entry in entries:
                    stages = list(stage_names)
                    random.shuffle(stages)
                    for stage in stages:
                        if len(stage_buckets[stage]) < num_samples_per_ngap // num_stages:
                            if random.random() < 1.0:  # Always include the entry
                                stage_buckets[stage].append(entry)
                                used += 1
                            break
                    if used >= num_samples_per_ngap:
                        break

            # Add entries to the dataset
            for stage in stage_names:
                self.data.extend([(entry, stage) for entry in stage_buckets[stage]])

        if len(self.data) == 0:
            raise ValueError(f"No valid balanced samples found in {path}")

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        entry, stage = self.data[idx]
        input_ids, target_ids = entry[stage]
        return (
            torch.tensor(input_ids, dtype=torch.long).to(self.device),
            torch.tensor(target_ids, dtype=torch.long).to(self.device)
        )

    def find_input_indices(self, token_ids, marker):
        matches = []
        L = len(marker)
        for i in range(len(token_ids) - L + 1):
            if token_ids[i:i+L] == marker:
                matches.append(i)
        return matches

class StageViewDataset(torch.utils.data.Dataset):
    def __init__(self, full_dataset, stage):
        # Initialize with full dataset and stage
        self.stage = stage
        self.device = full_dataset.device

        # Filter data to include only the specified stage
        self.data = [entry for entry, stored_stage in full_dataset.data if stored_stage == stage]

    def __len__(self):
        # Return the length of the filtered dataset
        return len(self.data)

    def __getitem__(self, idx):
        # Get the sample at the specified index
        entry = self.data[idx]
        input_ids, target_ids = entry[self.stage]
        return (
            torch.tensor(input_ids, dtype=torch.long).to(self.device),
            torch.tensor(target_ids, dtype=torch.long).to(self.device)
        )

class AlignDataFetcher:
    def __init__(self, data_dir, split, block_size, batch_size, loss_scheme='ntp', device=None):
        self.loss_scheme = loss_scheme
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

        # Load and cache data in memory
        data_file = os.path.join(data_dir, f"{split}.pkl")
        with open(data_file, "rb") as f:
            self.data = pickle.load(f)

        if loss_scheme == 'loot':
            with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as m:
                meta = pickle.load(m)
            self.block_size = meta['tok_len'] if 'tok_len' in meta.keys() else block_size

        self.length = len(self.data)

    def get_batch(self):
        if self.loss_scheme == 'loot':
            x, y, m = self.get_loot_batch()
        elif self.loss_scheme == 'ntp':
            x, y, m = self.get_ntp_batch()
        else:
            raise ValueError(f"loss_scheme '{self.loss_scheme}' is not valid option")
        return x, y, m

    def get_ntp_batch(self):
        # For ntp, treat the entire data as one long sequence
        ix = torch.randint(self.length - self.block_size, (self.batch_size,))
        x = torch.stack([torch.from_numpy((self.data[i:i+self.block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((self.data[i+1:i+1+self.block_size]).astype(np.int64)) for i in ix])
        m = None
        if 'cuda' in self.device:
            # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            x = x.pin_memory().to(self.device, non_blocking=True) 
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y, m

    def get_loot_batch(self):
        ix = torch.randint(self.length, (self.batch_size,))
        x = torch.stack([torch.from_numpy(self.data[i]['text'][:-1].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(self.data[i]['text'][1:].astype(np.int64)) for i in ix])
        m = torch.stack([torch.from_numpy(self.data[i]['mask'].astype(np.int64)) for i in ix])
        # s = torch.from_numpy(self.data[idx]['score'].astype(np.float16))
        if 'cuda' in self.device:
            # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            x = x.pin_memory().to(self.device, non_blocking=True) 
            y = y.pin_memory().to(self.device, non_blocking=True)
            m = m.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
            m = m.to(self.device)
        return x, y, m


class AlignDataset(torch.utils.data.Dataset):
    """
    NOTE: This class is deprecated and no longer in use.

    This dataset class was originally used for training with torch.utils.data.Dataset
    and DataLoader. However, due to potential memory accumulation issues and inefficiencies
    with random sampling and caching, we've moved away from using this class.

    It will likely be removed in future versions in favor of a simpler and more controlled
    batch-fetching approach (e.g., get_batch() style, similar to nanoGPT).

    -- Deprecated after investigation on CUDA memory increase issues --
    """
    def __init__(self, data_dir, split, block_size, loss_scheme="ntp", device=None):
        if split == "train":
            with open(os.path.join(data_dir, "train.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)
        else:
            with open(os.path.join(data_dir, "val.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)

        self.loss_scheme = loss_scheme
        if loss_scheme == 'loot':
            with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as m:
                meta = pickle.load(m)
            block_size = meta['tok_len'] if 'tok_len' in meta.keys() else block_size

        self.block_size = block_size
        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if self.loss_scheme == 'loot':
            x, y, m = self.get_loot_item(idx)
        elif self.loss_scheme == 'ntp':
            x, y, m = self.get_ntp_item()
        else:
            raise ValueError(f"loss_scheme '{self.loss_scheme}' is not valid option")
        if 'cuda' in self.device:
            # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            x, y = x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
            m = m.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
            m = m.to(self.device)
        return x, y, m

    def get_ntp_item(self):
        ix = torch.randint(len(self.data) - self.block_size, (1,))
        x = torch.from_numpy((self.data[ix:ix+self.block_size]).astype(np.int64))
        y = torch.from_numpy((self.data[ix+1:ix+1+self.block_size]).astype(np.int64))
        m = torch.ones(len(y)+1).to(torch.int64)
        return x, y, m

    def get_loot_item(self,idx):
        x = torch.from_numpy(self.data[idx]['text'][:-1].astype(np.int64))
        y = torch.from_numpy(self.data[idx]['text'][1:].astype(np.int64))
        m = torch.from_numpy(self.data[idx]['mask'].astype(np.int64))
        # s = torch.from_numpy(self.data[idx]['score'].astype(np.float16))
        return x, y, m


# TODO: make custom DataLoader which does not use collate function
class TestDataset(torch.utils.data.Dataset):
    
    def __init__(self, data_dir, device=None):
        super().__init__()
        # evaluate with val set for now TODO: split test set?
        with open(os.path.join(data_dir, "test.pkl"), "rb") as data_handle:
            self.data = pickle.load(data_handle)

        self.device = device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        start = torch.from_numpy(self.data[idx]['input'].astype(np.int64))
        tgt = np.array(self.data[idx]['target'])
        if 'cuda' in self.device:
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
            start = start.pin_memory().to(self.device, non_blocking=True)
        else:
            start = start.to(self.device)
        return start, tgt


class ProbeDataset(torch.utils.data.Dataset):

    def __init__(self, task, data_dir, split, stoi):
        super().__init__()
        
        if split == 'train':
            with open(os.path.join(data_dir, "train.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)
        else:
            with open(os.path.join(data_dir, "val.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)

        self.stoi = stoi
        self.itos = {v:k for k, v in stoi.items()}

        if not "sc" in task:
            # biopython hack to get align matrix
            # TODO: add [match, mismatch, gapopen, gapextend] args hyperparams
            self.match_fn = pairwise2.identity_match(5, -4) # match, mismatch
            self.gap_A_fn = pairwise2.affine_penalty(-5, -5, 0) # gapopen, gapextend, penalize_extend_when_opening
            self.gap_B_fn = pairwise2.affine_penalty(-5, -5, 0) # DO NOT CHANGE "penalize_extend_when_opening"

        self.task = task

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq = torch.from_numpy(self.data[idx]["text"].astype(np.int64))

        if not "sc" in self.task:
            aln_pos = torch.nonzero(torch.where(seq==self.stoi["[ALN]"], 1, 0))
            orig = seq[:aln_pos]
            prompt_len = len(orig)//2
            qseq = "".join(transform(orig[1:prompt_len].tolist(), self.itos))
            sseq = "".join(transform(orig[prompt_len+1:].tolist(), self.itos))

            mat = pairwise2._make_score_matrix_generic(
                qseq, sseq, self.match_fn, self.gap_A_fn, self.gap_B_fn, 
                (True, True), True, True # (penalize_end_gaps), align_globally, score_only
            )
            # biopython returns (score_matrix, trace_matrix, best_score)
            tgt = torch.Tensor(mat[0])
        else:
            tgt = torch.from_numpy(self.data[idx]["score"].astype(np.float16))
            tgt = tgt.unsqueeze(0)
        
        return seq[:-1], tgt


class PathProbeDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, split, stoi, probe_dash=False):
        super().__init__()

        meta = pickle.load(open(os.path.join(data_dir, "meta.pkl"), "rb"))
        if split == 'train':
            with open(os.path.join(data_dir, "train.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)
        else:
            with open(os.path.join(data_dir, "val.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)

        self.stoi = stoi
        self.itos = {v:k for k, v in stoi.items()}
        self.meta = meta
        self.probe_dash = probe_dash
        self.is_reverse = "r" in meta["opts"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        prompt = torch.from_numpy(self.data[idx]["text"].astype(np.int64))

        aln_pos = torch.nonzero(torch.where(prompt==self.stoi["[ALN]"], 1, 0))
        if not self.probe_dash:
            alns = extract_alignment(prompt, self.stoi)
            alns = [a.flip(0) for a in alns] if self.is_reverse else alns
            pthmap = torch.Tensor(self.get_aln_path(*extract_alignment(prompt, self.stoi), self.meta["seq_len"]+1))
        else:
            pthmap = torch.eq(prompt[aln_pos+1:], self.stoi["-"]).float()

        return prompt[:-1], pthmap
    
    def get_aln_path(self, aln1, aln2, msz):
        path_map = torch.zeros(msz, msz)
        path_map[[0,-1], [0,-1]] = 1
        cell_pos = [0, 0]
        for e1, e2 in zip(aln1, aln2):
            if self.stoi["-"] == e1:
                cell_pos[1] += 1 # indel, right
                path_map[*cell_pos] = 1
            elif self.stoi["-"] == e2:
                cell_pos[0] += 1 # indel, bottom
                path_map[*cell_pos] = 1
            else:
                cell_pos[0] += 1
                cell_pos[1] += 1
                path_map[*cell_pos] = 1

        return path_map


class SeqProbeDataset(torch.utils.data.Dataset):

    def __init__(self, task, data_dir, split, stoi, tgt_start_idx=None, substr_size=None):
        super().__init__()
        
        if split == 'train':
            with open(os.path.join(data_dir, "train.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)
        else:
            with open(os.path.join(data_dir, "val.pkl"), "rb") as data_handle:
                self.data = pickle.load(data_handle)

        self.parse_seq_probe_tgt(tgt_start_idx)
        self.substr_size = substr_size

        # entire (a1, a2) or a^i probing
        if "all" in task:
            self.substr_size = 2*int(data_dir.split("/")[-1].split("align")[-1])
        # subsequence
        elif "sub" in task:
            self.substr_size = substr_size
            assert self.tgt_type != "a1a2" and self.start_idx is not None
        # single token
        else:
            self.substr_size = 1
            assert self.tgt_type != "a1a2" and self.start_idx is not None

        self.stoi = stoi
        self.itos = {v:k for k, v in stoi.items()}
        self.task = task

    def parse_seq_probe_tgt(self, tgt_start_idx):
        if "_" in tgt_start_idx:
            self.tgt_type, start_idx = tgt_start_idx.split("_")
            self.start_idx = int(start_idx)
        elif "_" not in tgt_start_idx:
            self.tgt_type = tgt_start_idx
            self.start_idx = None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        prompt = torch.from_numpy(self.data[idx]["text"].astype(np.int64))
        masks = torch.from_numpy(self.data[idx]["mask"].astype(np.int64))

        if "all" in self.task:
            aln_pos = torch.nonzero(torch.where(prompt==self.stoi["[ALN]"], 1, 0))
            if self.tgt_type == "a1":
                # not including [SEP]
                sep_pos = torch.nonzero(torch.where(prompt[aln_pos:]==self.stoi["[SEP]"], 1, 0))
                tgt = prompt[aln_pos+1:aln_pos+sep_pos]
                probe_mask = masks[aln_pos+1:aln_pos+sep_pos]

                pad_len = self.substr_size - tgt.shape[0]
                if pad_len > 0:
                    pad_tensor = torch.full((pad_len,), self.stoi["[PAD]"], dtype=tgt.dtype)
                    tgt = torch.cat((tgt, pad_tensor), dim=0)
                    probe_mask = torch.cat([probe_mask, torch.full((pad_len,), 0)], dim=0)
            else:
                tgt = prompt[aln_pos+1:]
                probe_mask = masks[aln_pos+1:]
                if self.substr_size != tgt.shape:
                    self.substr_size = tgt.shape[0]

        else:
            a1, a2 = extract_alignment(prompt, self.stoi)
            if self.tgt_type == "a1":
                tgt = a1[self.start_idx:self.start_idx+self.substr_size]
            elif self.tgt_type == "a2":
                tgt = a2[self.start_idx:self.start_idx+self.substr_size]
            # tgt = tgt.squeeze(0)
            probe_mask = torch.ones_like(tgt)

        return prompt[:-1], tgt, probe_mask
