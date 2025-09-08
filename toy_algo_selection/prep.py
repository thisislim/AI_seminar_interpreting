import os
import random
import pickle

from typing import List

from configurator import resolve_config_from_cli

def generate_and_save(
    num_samples: int,
    seq_length: int,
    alphabet: List[str],
    p_noop: float,
    num_op: int,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
):
    """
    Generates a toy dataset of copy/insert/delete/reverse operations,
    splits into train/val/test, and writes to text files.
    """
    random.seed(seed)

    # --- helper to make one example ---
    def make_example(num_op) -> tuple[str, str, str, int]:
        orig = ''.join(random.choice(alphabet) for _ in range(seq_length))

        flag, pos, mod = [], [], []
        m = orig
        for _ in range(num_op):
            # with probability p_noop do no-op, else pick one of i/d/r
            if random.random() < p_noop:
                f, p, m = 'n', 0, m
            else:
                f = random.choice(['i', 'd', 's', 'r'])
                if f == 'i':
                    p = random.randrange(len(m) + 1)
                    m = m[:p] + '-' + m[p:]
                elif f == 'd':
                    p = random.randrange(len(m))
                    m = m[:p] + m[p+1:]
                elif f == 's':
                    p = random.randrange(len(m))
                    m = m[:p] + '-' + m[p+1:]
                else:  # reverse
                    # TODO replace 'reverse' with 'substitution'
                    p = 0
                    m = m[::-1]
            flag.append(f)
            pos.append(p)
            mod.append(m)

        return orig, mod, flag, pos

    def write_sample(sample):
        orig, mod, flag, pos = sample
        ops = [f"[{f}, {p}]" for f, p in zip(flag, pos)]
        return f"[{', '.join(ops)}]. {orig}>{'>'.join(mod)}\n"

    # --- split sizes ---
    n_train = num_samples
    n_val  = int(num_samples * val_ratio)
    n_test = int(num_samples * test_ratio)
    n_total = num_samples + n_val + n_test

    # --- generate all samples ---
    samples = [make_example(num_op) for _ in range(n_total)]
    count_nop = [int(orig == mod[-1]) for orig, mod, _, _ in samples]
    p_end_nop = sum(count_nop)/len(count_nop)
    print(f"number of end-to-end no-op samples: {sum(count_nop)} / {len(count_nop)}")

    # --- build output directory ---
    # lam = p_end_nop/(1-p_end_nop)
    # lam = f"{lam:.1f}".replace('.', 'p') # 0.3 → "0p3"
    p_nop_str = f"{p_noop:.2f}".replace('.', 'p') # 0.3 → "0p3"
    base_dir = os.path.dirname(os.path.relpath(__file__))
    out_dir = os.path.join(base_dir, "data", f"{num_samples}_{num_op}_nop{p_nop_str}")
    os.makedirs(out_dir, exist_ok=True)

    samples = [write_sample(s) for s in samples]
    random.shuffle(samples)

    # get all the unique characters that occur in this text
    chars = sorted(list(set(''.join(samples))))
    vocab_size = len(chars)
    print("all the unique characters:", ''.join(chars))
    print(f"vocab size: {vocab_size:,}")

    # create a mapping from characters to integers
    stoi = { ch:i for i,ch in enumerate(chars) }
    itos = { i:ch for i,ch in enumerate(chars) }

    splits = {
        "train": samples[:n_train],
        "val":   samples[n_train:n_train+n_val],
        "test":  samples[n_train+n_val:]
    }

    meta = {
        'vocab_size': vocab_size,
        'seq_len': config.seq_len,
        'stoi': stoi,
        'itos': itos,
        'p_end_nop': p_end_nop
    }
    print(f"metadata keys: {list(meta.keys())}")
    with open(os.path.join(out_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)

    # --- write out ---
    for split_name, records in splits.items():
        file_path = os.path.join(out_dir, f"{split_name}.txt")
        with open(file_path, 'w') as f:
            for rec in records:
                f.write(rec)

    print(f"✅ Saved {num_samples} examples under '{out_dir}/' "
          f"→ train/{len(splits['train'])}, val/{len(splits['val'])}, test/{len(splits['test'])}")

if __name__ == "__main__":
    config = resolve_config_from_cli()

    generate_and_save(
        num_samples=config.num_samples,
        seq_length=config.seq_len,
        alphabet=list("ACGT"),
        p_noop=config.p_noop,
        num_op=config.num_op,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=config.seed
    )