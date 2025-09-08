Below is an example of the configuration parameters:

```
seq_len: 5              # Maximum sequence length
npair: 1048576          # Number of sequence pairs to generate
gap_penalty: -5         # Gap penalty for alignment scoring

nthreads: 8             # Number of threads for parallel processing

vocab_path: "config/vocab/align.json"  # Path to vocab file
out_dir: "data/align5/"  # Output directory (must end with "/")
force_name: False        # If True, overrides the dataset name

save_raw: True          # If True, saves the raw generated sequences & alignments before tokenization

# Data generation options
exhaustive: False       # If True, generates all possible sequence pairs
reverse: False          # If True, generates reversed alignments (same order as tracing back NW matrix)
varying_len: False      # If True, allows sequences of varying lengths
joint: False            # If True, generates (a1_j, a2_j) tokens jointly(simultaneously) in alignment
pad_between: False      # If True, pads between components of the prompt for proper positioning of special tokens
```

You can run the preprocessing script using the following command. 
This works for all `*.py` files that starts with align.
(`align*.py`)

```
# align5rb
python -m prep.align config/prep_align5.yaml --pad_between=True --reverse=True

# align5jb
python -m prep.align config/prep_align5.yaml --vocab_path=config/vocab/align_j.json --joint=True --pad_between=True
```

## Sampling
You can sample data with `num_sample` arg. 
```
python -m prep.align config/prep_align5.yaml --exhaustive=True --reverse=True --num_sample=10000
```
This will make `data/align5re_N10000` and generate all the sequences and alignments there.
However, if you already have your json files created and don't wish to go over that again,
you can do something like this:
```
# make shell script and run
d = 100000
output_dir="align5re_N${d}";
mkdir -p "data/$output_dir";
scp data/align5re/*.json data/$output_dir/;
python -m prep.align config/prep_align5.yaml --exhaustive=True --reverse=True --num_sample=$d;
```

<!-- ### Sample by Edit distance
```
python -m prep.sample_align_by_ed config/prep_align5.yaml --exhaustive=True
python -m prep.sample_reason_simple_by_ed config/prep_align5.yaml
``` -->

## Mix with Shakespeare
You can run 
```
python -m prep.shakespeare_align_mix --align_dataset=align5e_N100000 --reason_dataset=align5e_reason_simple_N100000
```
**Note that** `align_dataset` & `reason_dataset` should be created beforehand.