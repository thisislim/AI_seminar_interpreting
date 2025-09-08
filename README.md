
# AI 창의자율연구

## Overview  
This repository explores the **mechanistic interpretability** of GPT using **[nanoGPT](https://github.com/karpathy/nanoGPT)**. 
The goal is to investigate the underlying mechanisms that govern GPT's algorithmic capabilities.


## install

<!-- ```
pip install torch numpy transformers datasets tiktoken wandb tqdm
``` -->

Dependencies:

- [pytorch](https://pytorch.org) <3
- [numpy](https://numpy.org/install/) <3
-  `transformers` for huggingface transformers <3 (to load GPT-2 checkpoints)
-  ~~`datasets` for huggingface datasets <3 (if you want to download + preprocess OpenWebText)~~
-  `tiktoken` for OpenAI's fast BPE code <3
-  `wandb` for optional logging <3
-  `tqdm` for progress bars <3
-  `omegaconf` for yaml configs
-  `matplotlib`
-  `seaborn`
-  `biopython==1.84`
-  `python-Levenshtein`

## quick start

### prepare align data:

```sh
python -m prep.align config/prep_align10.yaml
```

This creates a `train.pkl` and `val.pkl` in that data directory. check [probe](probe/REAME.md) for arguments. 

### Train align model

Insert config file path without `--`, e.g. `config/train_align.yaml`. 
You can override the first config file by appending additional yaml config path or updating particular argument.
e.g. `--foo=bar`

```sh
python train.py config/train_dnagpt2.yaml config/train_align.yaml --out_dir=runs/aln10-rope --wandb_run_name=aln10-rope --dataset=align10 --rotary=True --batch_size=512
```

### eval pretrained model

```sh
python eval.py config/eval_dna.yaml --out_dir="runs/aln10-rope" --device="cuda"
```

### Train & Evaluate in a go

This will train and evaluate the model you trained sequentially. 
There is no need to feed eval.yaml config path.

```sh
python main.py config/train_dnagpt2.yaml config/train_align.yaml --out_dir=runs/aln10-rope --wandb_run_name=aln10-rope --dataset=align10 --rotary=True --batch_size=512
```

### Linear Probing:
```sh
python probe.py runs/aln5-rope/config.yaml config/probing.yaml --layers=2 --activation=True
```

