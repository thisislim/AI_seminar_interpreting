import os
import random
import pickle
from typing import List
from configurator import resolve_config_from_cli
from .toy_utils import subset_sum, subset_sum_v2


io_template = "S={S}, T={T} > {ans}\n"

cot_template = """
Input:
S={S}, T={T}
Target:
M={steps}.
{ans}
"""

cot_template_v2 = """
Input:
S={S}, T={T}
Target:
M={steps}
{T} in M > {ans}.
{ans}
"""

def generate_and_save(
    num_samples: int,
    set_size: int,
    s_digit: int,
    t_digit: int,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
    ):
    """
    Generates a toy dataset of subset sum,
    splits into train/val/test, and writes to text files.

    Args:
        s_digit: digit of set elements. e.g., if s_digit = 3, numbers are between 1 and 999
        t_digit: digit of target.
    """
    random.seed(seed)

    # --- helper to make one example ---
    def make_example():
        S = list(random.sample(range(1, 10**s_digit), set_size))
        T = random.randint(0, 10**t_digit - 1)
        tab, ans = subset_sum_v2(S, T)
        # tab = str(tab).replace("True", "O").replace("False", "X")
        ans = "O" if ans else "X" # True: O, False: X
        step = f"{tab}"

        return S, T, step, ans

    def write_cot_sample(sample):
        S, T, step, ans = sample
        return cot_template_v2.format(S=S, T=T, steps=step, ans=ans)
    
    def write_io_sample(sample):
        S, T, _, ans = sample
        return io_template.format(S=S, T=T, ans=ans)

    # --- split sizes ---
    n_train = num_samples
    n_val = int(num_samples * val_ratio)
    n_test = int(num_samples * test_ratio)
    n_total = num_samples + n_val + n_test

    # --- generate all samples ---
    samples = [make_example() for _ in range(n_total)]
    random.shuffle(samples)

    splits = {
        "train": samples[:n_train],
        "val":   samples[n_train:n_train + n_val],
        "test":  samples[n_train + n_val:]
    }

    # --- build output directories ---
    base_dir = os.path.dirname(os.path.relpath(__file__))
    out_dir_io = os.path.join(base_dir, "data", f"v2-io_{num_samples}_{set_size}_s{s_digit}_t{t_digit}")
    os.makedirs(out_dir_io, exist_ok=True)

    # --- write out datasets ---
    # IO format
    io_all_text = [write_io_sample(s) for s in samples]
    io_len = [len(s) for s in io_all_text]
    io_avg_len = sum(io_len) / len(io_all_text)
    print(f"io format avg len (max len): {io_avg_len:.2f} ({max(io_len)})")
    io_chars = sorted(list(set(''.join(io_all_text))))
    io_vocab_size = len(io_chars)
    io_stoi = {ch: i for i, ch in enumerate(io_chars)}
    io_itos = {i: ch for i, ch in enumerate(io_chars)}
    io_meta = {
        'vocab_size': io_vocab_size,
        'set_size': set_size,
        'stoi': io_stoi,
        'itos': io_itos
    }
    with open(os.path.join(out_dir_io, 'meta.pkl'), 'wb') as f:
        pickle.dump(io_meta, f)
    for split_name, records in splits.items():
        with open(os.path.join(out_dir_io, f"{split_name}.txt"), 'w') as f:
            for rec in records:
                f.write(write_io_sample(rec))

    # CoT format
    out_dir_cot = os.path.join(base_dir, "data", f"v2-cot_{num_samples}_{set_size}_s{s_digit}_t{t_digit}")
    os.makedirs(out_dir_cot, exist_ok=True)

    cot_all_text = [write_cot_sample(s) for s in samples]
    cot_len = [len(s) for s in cot_all_text]
    cot_avg_len = sum(cot_len) / len(cot_all_text)
    print(f"cot format avg len: {cot_avg_len:.2f} ({max(cot_len)})")
    cot_chars = sorted(list(set(''.join(cot_all_text))))
    cot_vocab_size = len(cot_chars)
    cot_stoi = {ch: i for i, ch in enumerate(cot_chars)}
    cot_itos = {i: ch for i, ch in enumerate(cot_chars)}
    cot_meta = {
        'vocab_size': cot_vocab_size,
        'list_len': set_size,
        'stoi': cot_stoi,
        'itos': cot_itos
    }
    with open(os.path.join(out_dir_cot, 'meta.pkl'), 'wb') as f:
        pickle.dump(cot_meta, f)
    for split_name, records in splits.items():
        with open(os.path.join(out_dir_cot, f"{split_name}.txt"), 'w') as f:
            for rec in records:
                f.write(write_cot_sample(rec))

    print(f"✅ Saved\n - IO dataset : {out_dir_io} \n - CoT dataset : {out_dir_cot}")
    print(f"→ train/{n_train}, val/{n_val}, test/{n_test}")

if __name__ == "__main__":
    config = resolve_config_from_cli()
    generate_and_save(
        num_samples=config.num_samples,
        set_size=config.set_size,
        s_digit=config.s_digit,
        t_digit=config.t_digit,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=config.seed
    )
