import os
import random
import pickle
from typing import List
from configurator import resolve_config_from_cli


# Mapping from integer to DNA
IDX2SYM = {0: "A", 1: "C", 2: "G", 3: "T"}

io_template = "{a} + {b} mod {mod} = {ans}\n"

cot_template = """
Input:
{a} + {b} mod {mod}
Target:
{scratch}.
{ans}
"""

def generate_and_save(
    num_samples: int,
    list_length: int,
    n_digit: int,
    mod: int,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
    ):
    """
    Generates a toy dataset of list-wise modular addition,
    splits into train/val/test, and writes to text files.
    """
    random.seed(seed)

    # --- helper to make one example ---
    def make_example() -> tuple[str, str, str]:
        a = [random.randint(0, 10**n_digit - 1) for _ in range(list_length)]
        b = [random.randint(0, 10**n_digit - 1) for _ in range(list_length)]
        sums = [(x + y) % mod for x, y in zip(a, b)]
        syms = [IDX2SYM[s] for s in sums]

        # symbolic scratchpad
        scratch_lines = [
            f"{x}+{y}={(x+y)}, {(x+y)}%{mod}={(x+y)%mod} > {IDX2SYM[(x+y)%mod]}"
            for x, y in zip(a, b)
        ]
        scratch_str = "\n".join(scratch_lines)
        return str(a), str(b), scratch_str, ''.join(syms)

    def write_cot_sample(sample):
        a, b, scratch, ans = sample
        return cot_template.format(a=a, b=b, mod=mod, scratch=scratch, ans=ans)
    
    def write_io_sample(sample):
        a, b, _, ans = sample
        return io_template.format(a=a, b=b, mod=mod, ans=ans)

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
    out_dir_io = os.path.join(base_dir, "data", f"str_io_{num_samples}_{n_digit}d_mod{mod}")
    os.makedirs(out_dir_io, exist_ok=True)

    # --- write out datasets ---
    # IO format
    io_all_text = [write_io_sample(s) for s in samples]
    io_chars = sorted(list(set(''.join(io_all_text))))
    io_vocab_size = len(io_chars)
    io_stoi = {ch: i for i, ch in enumerate(io_chars)}
    io_itos = {i: ch for i, ch in enumerate(io_chars)}
    io_meta = {
        'vocab_size': io_vocab_size,
        'list_len': list_length,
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
    out_dir_cot = os.path.join(base_dir, "data", f"str_cot_{num_samples}_{n_digit}d_mod{mod}")
    os.makedirs(out_dir_cot, exist_ok=True)

    cot_all_text = [write_cot_sample(s) for s in samples]
    cot_chars = sorted(list(set(''.join(cot_all_text))))
    cot_vocab_size = len(cot_chars)
    cot_stoi = {ch: i for i, ch in enumerate(cot_chars)}
    cot_itos = {i: ch for i, ch in enumerate(cot_chars)}
    cot_meta = {
        'vocab_size': cot_vocab_size,
        'list_len': list_length,
        'stoi': cot_stoi,
        'itos': cot_itos
    }
    with open(os.path.join(out_dir_cot, 'meta.pkl'), 'wb') as f:
        pickle.dump(cot_meta, f)
    for split_name, records in splits.items():
        with open(os.path.join(out_dir_cot, f"{split_name}.txt"), 'w') as f:
            for rec in records:
                f.write(write_cot_sample(rec))

    print(f"✅ Saved IO dataset under {out_dir_io} and CoT dataset under {out_dir_cot}")
    print(f"→ train/{n_train}, val/{n_val}, test/{n_test}")

if __name__ == "__main__":
    config = resolve_config_from_cli()
    generate_and_save(
        num_samples=config.num_samples,
        list_length=config.list_len,
        n_digit=config.n_digit,
        mod=4,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=config.seed
    )
