"""
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

To run on a single GPU, example:
$ python train.py --batch_size=32 --compile=False

To run with DDP on 4 gpus on 1 node, example:
$ torchrun --standalone --nproc_per_node=4 train.py

To run with DDP on 4 gpus across 2 nodes, example:
- Run on the first (master) node with example IP 123.456.123.456:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- Run on the worker node:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(If your cluster does not have Infiniband interconnect prepend NCCL_IB_DISABLE=1)
"""

import os
import re
import time
import math
import pickle
from contextlib import nullcontext
from itertools import cycle
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from omegaconf import OmegaConf
import Levenshtein

from model.transformer import GPTConfig, GPT
from utils.data import AlignDataFetcher, TestDataset, ScratchStageDataset, StageViewDataset, collate_by_length
from utils.metric import aln_acc
from utils.eval import generate_align_batch_in_train, generate_stage_batch_in_train
from utils.sequence import pairwise_align
from configurator import resolve_config_from_cli


def train(config):
    # various inits, derived attributes, I/O setup
    ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
    if ddp:
        # init_process_group(backend=config.backend)
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        device = f'cuda:{ddp_local_rank}'
        torch.cuda.set_device(device)
        master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
        seed_offset = ddp_rank # each process gets a different seed
        # world_size number of processes will be training simultaneously, so we can scale
        # down the desired gradient accumulation iterations per process proportionally
        assert config.gradient_accumulation_steps % ddp_world_size == 0
        config.gradient_accumulation_steps //= ddp_world_size
    else:
        # if not ddp, we are running on a single gpu, and one process
        master_process = True
        seed_offset = 0
        ddp_world_size = 1
        device = config.device

    if master_process:
        print(OmegaConf.to_yaml(config))

    tokens_per_iter = config.gradient_accumulation_steps * ddp_world_size * config.batch_size * config.block_size
    print(f"tokens per iteration will be: {tokens_per_iter:,}")

    if master_process:
        os.makedirs(config.out_dir, exist_ok=True)
    torch.manual_seed(config.seed + seed_offset)
    torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
    torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
    device_type = 'cuda' if 'cuda' in config.device else 'cpu' # for later use in torch.autocast
    # note: float16 data type will automatically use a GradScaler
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[config.dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    use_reason = False
    reason_simple = False
    if 'reason' in config.dataset:
        use_reason = True
        if 'simple' in config.dataset:
            reason_simple = True

    # data loader
    data_dir = os.path.join('data', config.dataset)
    train_data = AlignDataFetcher(data_dir, "train", config.block_size, config.batch_size, config.loss_scheme, device)
    val_data = AlignDataFetcher(data_dir, "val",  config.block_size, config.batch_size, config.loss_scheme, device)

    test_dset = TestDataset(data_dir, device=device)
    test_loader = torch.utils.data.DataLoader(test_dset,
                                              batch_size=config.batch_size,
                                              collate_fn=collate_by_length,
                                              shuffle=True)
    test_loader_iter = cycle(test_loader)

    # set max_new_tokens
    with open(os.path.join(data_dir, 'train.txt'), 'r') as f:
        train_txts = f.read()
    if use_reason:
        if reason_simple:
            train_txts_filtered = train_txts.rstrip().split('Input:\n')[1:]
            train_txts_filtered = [t if ('\n\n' not in t and '$' not in t) else '' for t in train_txts_filtered]
            max_new_tokens = max([len(t.split('Target:\n')[-1]) for t in train_txts_filtered])

    else:
        max_new_tokens = max([len(t.split('>')[-1]) for t in train_txts.rstrip().split('\n')])
    print('max_new_tokens:', max_new_tokens)

    iter_num = 0
    best_val_loss = 1e9

    # attempt to derive vocab_size from the dataset
    meta_path = os.path.join(data_dir, 'meta.pkl')
    meta_vocab_size = None
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta['vocab_size']
        print(f"found vocab_size = {meta_vocab_size} (from {meta_path})")
        stoi, itos = meta['stoi'], meta['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
        if stoi == itos == 'gpt2':
            import tiktoken
            print("using GPT2 BPE tokenizer")
            enc = tiktoken.get_encoding("gpt2")
            encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
            decode = lambda l: enc.decode(l)
        # set block_size to tok_len NOTE remove when ids are concatenated.
        config.block_size = meta['tok_len'] - 1 if config.loss_scheme == 'loot' else config.block_size

    # save yaml config to local
    if master_process:
        with open(os.path.join(config.out_dir, "config.yaml"), "w") as yf:
            OmegaConf.save(config=config, f=yf)

    if use_reason:
        # for section evaluation
        train_full_dset = ScratchStageDataset(
            data_dir, "train", encode, device=device,
            eval_iter=config.eval_iters,
            batch_size=config.batch_size
        )
        val_full_dset = ScratchStageDataset(
            data_dir, "val", encode, device=device,
            eval_iter=config.eval_iters,
            batch_size=config.batch_size
        )
        # Choose stage
        stages = ['i2m', 'im2d', 'imd2t', 'imdt2o']

        train_stage_loaders = {}
        val_stage_loaders = {}
        train_max_new_tokens = {}
        val_max_new_tokens = {}
        
        for stage in stages:
            train_dset = StageViewDataset(train_full_dset, stage)
            val_dset = StageViewDataset(val_full_dset, stage)
            train_loader = torch.utils.data.DataLoader(
                train_dset,
                batch_size=config.batch_size,
                collate_fn=collate_by_length,
                shuffle=False
            )
            val_loader = torch.utils.data.DataLoader(
                val_dset,
                batch_size=config.batch_size,
                collate_fn=collate_by_length,
                shuffle=False
            )

            # Save to dict
            train_stage_loaders[stage] = cycle(train_loader)
            val_stage_loaders[stage] = cycle(val_loader)

            train_max_new_tokens[stage] = max(len(tgt) for _, tgt in train_dset)
            val_max_new_tokens[stage] = max(len(tgt) for _, tgt in val_dset)

    # model init
    model_args = dict(
        n_layer=config.n_layer, 
        n_head=config.n_head, 
        n_embd=config.n_embd, 
        block_size=config.block_size,
        bias=config.bias, 
        vocab_size=None, 
        rotary=True if config.rotary else False,
        pos_emb=config.pos_emb,
        dropout=config.dropout
    ) # start with model_args from command line

    if config.init_from == 'scratch':
        # init a new model from scratch
        print("Initializing a new model from scratch")
        # determine the vocab size we'll use for from-scratch training
        if meta_vocab_size is None:
            print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
        model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
    elif config.init_from == 'resume':
        print(f"Resuming training from {config.out_dir}")
        # resume training from a checkpoint.
        ckpt_path = os.path.join(config.out_dir, 'ckpt.pt')
        checkpoint = torch.load(ckpt_path, weights_only=False, map_location=device)
        checkpoint_model_args = checkpoint['model_args']
        # force these config attributes to be equal otherwise we can't even resume training
        # the rest of the attributes (e.g. dropout) can stay as desired from command line
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = checkpoint_model_args[k]
        # create the model
        gptconf = GPTConfig(**model_args)
        model = GPT(gptconf)
        state_dict = checkpoint['model']
        # fix the keys of the state dictionary :(
        # honestly no idea how checkpoints sometimes get this prefix, have to debug more
        unwanted_prefix = '_orig_mod.'
        for k,v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        iter_num = checkpoint['iter_num']
        best_val_loss = checkpoint['best_val_loss']
    elif config.init_from.startswith('gpt2'):
        print(f"Initializing from OpenAI GPT-2 weights: {config.init_from}")
        # initialize from OpenAI GPT-2 weights
        override_args = dict(dropout=config.dropout)
        model = GPT.from_pretrained(config.init_from, override_args)
        # read off the created config params, so we can store them into checkpoint correctly
        for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
            model_args[k] = getattr(model.config, k)
    # crop down the model block size if desired, using model surgery
    if config.block_size < model.config.block_size:
        model.crop_block_size(config.block_size)
        model_args['block_size'] = config.block_size # so that the checkpoint will have the right value
    model.to(device)

    # initialize a GradScaler. If enabled=False scaler is a no-op
    scaler = torch.amp.GradScaler(device_type, enabled=(config.dtype == 'float16'))

    # optimizer
    optimizer = model.configure_optimizers(config.weight_decay, 
                                           config.learning_rate, 
                                           (config.beta1, config.beta2), 
                                           device_type)
    if config.init_from == 'resume':
        optimizer.load_state_dict(checkpoint['optimizer'])
    checkpoint = None # free up memory

    # compile the model
    if config.compile:
        print("compiling the model... (takes a ~minute)")
        unoptimized_model = model
        model = torch.compile(model) # requires PyTorch 2.0

    # wrap model into DDP container
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    # helps estimate an arbitrarily accurate loss over either split using many batches
    @torch.no_grad()
    def eval_and_log(iter_num):
        losses = {}
        accuracies = {}
        model.eval()
        split = "val"
        # losses = torch.zeros(config.eval_iters)
        part_losses = {
            "aln_loss": [],
            "mat_loss": [],
            "dag_loss": [],
        }
        metrics = {
            "aln_acc": [],
            "mat_acc": [],
            "dag_acc": [],
        }
        stage_metrics = {
            "train/i2m_acc": [],
            "train/im2d_acc": [],
            "train/imd2t_acc": [],
            "train/imdt2o_acc": [],
            "val/i2m_acc": [],
            "val/im2d_acc": [],
            "val/imd2t_acc": [],
            "val/imdt2o_acc": [],
        }
        stage_metrics_ngap = defaultdict(list)
        metrics_attn = defaultdict(list)
        stats = {
            "edit": [],
            "ngap": []
        }

        for k in range(config.eval_iters):
            X, Y, M = val_data.get_batch()
            # max_new_tokens = max([len(y.item()) for y in Y])
            with ctx:
                logits, loss = model(X, Y, M)
                if use_reason:
                    stages = ['i2m', 'im2d', 'imd2t', 'imdt2o']
                    for stage in stages:
                        train_stage_batch = next(train_stage_loaders[stage])
                        val_stage_batch = next(val_stage_loaders[stage])
                        for start, tgt in train_stage_batch:
                            if ddp:
                                train_accuracies = generate_stage_batch_in_train(
                                    model.module, start, tgt, train_max_new_tokens[stage], 
                                    stage=stage,
                                    temperature=1.0, 
                                    top_k=1
                                )
                            else:
                                train_accuracies = generate_stage_batch_in_train(
                                    model, start, tgt, train_max_new_tokens[stage], 
                                    stage=stage,
                                    temperature=1.0, 
                                    top_k=1
                                )

                            # If stage is i2m, calculate difficulty based on ngap count
                            ngap_per_batch = defaultdict(list)
                            if stage == "i2m":
                                decoded_input = [decode(sample.cpu().tolist()) for sample in start]
                                for i, sample in enumerate(decoded_input):
                                    input_start_idx = len("Input:\n") 
                                    target_start_idx = sample.find("Target:\n")  
                                    seqs = sample[input_start_idx:target_start_idx].strip()
                                    s1, s2 = seqs.split(', ')  
                                    aln1 = pairwise_align([s1, s2], gap_penalty=-5)["aln1"]
                                    ngap_count = aln1.count("-")

                                    # Log the dynamic accuracy for this ngap count
                                    key = f"train/{stage}_ngap{ngap_count}" 
                                    ngap_per_batch[key].append(train_accuracies.get("i2m_acc", 0)[i].unsqueeze(0))

                                for key, acc_list in ngap_per_batch.items():
                                    flattened = [acc.squeeze() for acc in acc_list]
                                    acc_tensor = torch.stack(flattened)
                                    if key not in stage_metrics_ngap:
                                        stage_metrics_ngap[key] = [acc_tensor]
                                    else:
                                        stage_metrics_ngap[key].append(acc_tensor)
                                        
                            for key, val in train_accuracies.items():
                                stage_metrics["train/" + key].append(val)
    
                        for start, tgt in val_stage_batch:
                            if ddp:
                                val_accuracies = generate_stage_batch_in_train(
                                    model.module, start, tgt, val_max_new_tokens[stage], 
                                    stage=stage,
                                    temperature=1.0, 
                                    top_k=1
                                )
                            else:
                                val_accuracies = generate_stage_batch_in_train(
                                    model, start, tgt, val_max_new_tokens[stage], 
                                    stage=stage,
                                    temperature=1.0, 
                                    top_k=1
                                )
    
                            ngap_per_batch = defaultdict(list)
                            if stage == "i2m":
                                decoded_input = [decode(sample.cpu().tolist()) for sample in start]
                                for i, sample in enumerate(decoded_input):
                                    input_start_idx = len("Input:\n")  
                                    target_start_idx = sample.find("Target:\n") 
                                    seqs = sample[input_start_idx:target_start_idx].strip()
                                    s1, s2 = seqs.split(', ') 
                                    aln1 = pairwise_align([s1, s2], gap_penalty=-5)["aln1"]
                                    ngap_count = aln1.count("-")
                                    
                                    # Log the dynamic accuracy for this ngap count
                                    key = f"val/{stage}_ngap{ngap_count}"  # Dynamic key based on ngap count
                                    ngap_per_batch[key].append(val_accuracies.get("i2m_acc", 0)[i].unsqueeze(0))

                                for key, acc_list in ngap_per_batch.items():
                                    flattened = [acc.squeeze() for acc in acc_list]
                                    acc_tensor = torch.stack(flattened)

                                    if key not in stage_metrics_ngap:
                                        stage_metrics_ngap[key] = [acc_tensor]
                                    else:
                                        stage_metrics_ngap[key].append(acc_tensor)
                                        
                            for key, val in val_accuracies.items():
                                stage_metrics["val/" + key].append(val)
                                                                
                test_batch = next(test_loader_iter)
                for start, tgt in test_batch:
                    # just generate with temperature=1.0 , top_k=1 in train.py
                    # This is equivalent to torch.argmax

                    if ddp:
                        decoding, accuracies, attn_avg_batch = generate_align_batch_in_train(
                            model.module, start, tgt, max_new_tokens, 
                            decoder=decode, 
                            use_reason=use_reason, 
                            temperature=1.0, 
                            top_k=1, 
                            dset_name=config.dataset
                        )
                    else:
                        decoding, accuracies, attn_avg_batch = generate_align_batch_in_train(
                            model, start, tgt, max_new_tokens, 
                            decoder=decode, 
                            use_reason=use_reason, 
                            temperature=1.0, 
                            top_k=1, 
                            dset_name=config.dataset
                        )
                    for key, val in accuracies.items():
                        metrics[key].append(val)

                    if attn_avg_batch is not None:
                        for attn_name, attn_val in attn_avg_batch.items():
                            # ensure we convert to a Python float
                            metrics_attn[attn_name].append(
                                attn_val.item() if hasattr(attn_val, 'item') else float(attn_val)
                            )

                    seqs = [(str(t).replace('-', '').split(',')) for t in tgt]
                    stats["edit"].append(
                        torch.Tensor([Levenshtein.distance(s[0].strip(), s[1].strip()) for s in seqs])
                    )
                    stats["ngap"].append(
                        torch.Tensor([t.item().count('-')//2 for t in tgt])
                    )

            part_losses["aln_loss"].append(loss.item())

        if config.wandb_log:
            for d, t in zip(decoding, tgt):
                wandb_generation_table.add_data(iter_num, d, t.item())

        losses[split] = torch.Tensor(part_losses["aln_loss"]).mean().item()
        metrics['aln_acc'] = torch.cat(metrics["aln_acc"])
        accuracies[split] = metrics['aln_acc'].mean().item()
        
        # Initialize accuracy metrics for each stage (train/val)
        stages = ["i2m", "im2d", "imd2t", "imdt2o"]
        for stage in stages:
            accuracies[f"train/{stage}_acc"] = torch.tensor([]).mean().item()
            accuracies[f"val/{stage}_acc"] = torch.tensor([]).mean().item()

        ngap_tensor = torch.cat(stats["ngap"])
        max_ngap_count = ngap_tensor.max() if ngap_tensor.max() else 0
        max_ngap_count = int(max_ngap_count.item())
        
        if use_reason:
            accuracies["mat_acc"] = torch.cat(metrics["mat_acc"]).mean().item()
            accuracies["dag_acc"] = (torch.cat(metrics["dag_acc"]) if 'nodag' not in config.dataset else torch.tensor([])).mean().item()
            for stage in stages:
                accuracies[f"train/{stage}_acc"] = torch.cat(stage_metrics[f"train/{stage}_acc"]).mean().item()
                accuracies[f"val/{stage}_acc"] = torch.cat(stage_metrics[f"val/{stage}_acc"]).mean().item()

            # For i2m
            for ngap_count in range(max_ngap_count + 1):
                key_train = f"train/i2m_ngap{ngap_count}"
                key_val = f"val/i2m_ngap{ngap_count}"
                if key_train in stage_metrics_ngap.keys():
                    accuracies[key_train] = torch.cat(stage_metrics_ngap[key_train]).mean().item()
                if key_val in stage_metrics_ngap.keys():
                    accuracies[key_val] = torch.cat(stage_metrics_ngap[key_val]).mean().item()
        else:
            accuracies["mat_acc"] = torch.tensor([]).mean().item()
            accuracies["dag_acc"] = torch.tensor([]).mean().item()
            for ngap_count in range(max_ngap_count + 1):
                accuracies[f"train/i2m_ngap{ngap_count}"] = torch.tensor([]).mean().item()
                accuracies[f"val/i2m_ngap{ngap_count}"] = torch.tensor([]).mean().item()
            # For i2m
            for stage in stages:
                accuracies[f"train/{stage}_acc"] = torch.tensor([]).mean().item()
                accuracies[f"val/{stage}_acc"] = torch.tensor([]).mean().item()

        stats["edit"] = torch.cat(stats["edit"])
        stats["ngap"] = torch.cat(stats["ngap"])

        if attn_avg_batch is not None:
            attn_circuit = {}
            for attn_name, vals in metrics_attn.items():
                # assume attn_name is a tuple: (query_region, key_region, layer)
                q_region, k_region, layer = attn_name
                log_key = f"attn/{q_region}-{k_region}_layer{layer}"
                attn_circuit[log_key] = sum(vals) / len(vals)
        else:
            attn_circuit = None

        def _log(iter_num):
            feature_acc = {}

            for k in stats.keys():
                if k not in feature_acc.keys():
                    feature_acc[k] = {}
                print(f"accuracy by {k}")
                stats[k] = stats[k].to(torch.int32).tolist()
                for i, el in enumerate(stats[k]):
                    if el not in feature_acc[k].keys():
                        feature_acc[k][el] = []
                    feature_acc[k][el].append(metrics['aln_acc'][i])
                feature_acc[k] = dict(sorted(feature_acc[k].items()))

                for el in feature_acc[k].keys():
                    feature_acc[k][el] = torch.Tensor(feature_acc[k][el])
                    print(f"{k}={el}:", feature_acc[k][el].mean().item())

            if config.wandb_log:
                log_dict = {
                    "iter": iter_num,
                    "val/loss": losses['val'],
                    "val/acc": accuracies['val'],
                }
                if use_reason:
                    log_dict.update({"val/mat_acc": accuracies["mat_acc"], "val/dag_acc": accuracies['dag_acc']})
                    # Add train stage accuracies to log_dict
                    for stage in ["i2m", "im2d", "imd2t", "imdt2o"]:
                        log_dict[f"train/{stage}_acc"] = accuracies[f"train/{stage}_acc"]
                        log_dict[f"val/{stage}_acc"] = accuracies[f"val/{stage}_acc"]      
                    
                    for ngap_count in range(max_ngap_count + 1):
                        key_train = f"train/i2m_ngap{ngap_count}"
                        key_val = f"val/i2m_ngap{ngap_count}"
                        if key_train in stage_metrics_ngap.keys():
                            log_dict[key_train] = accuracies.get(key_train, 0)
                        if key_val in stage_metrics_ngap.keys():
                            log_dict[key_val] = accuracies.get(key_val, 0)
            
                # log attention circuit
                if attn_circuit is not None:
                    log_dict.update(attn_circuit)
                # log accuracy by algorithm difficulty (edit / ngap)
                difficulty = {}
                for ft in feature_acc.keys():
                    for el in feature_acc[ft]:
                        difficulty[f"difficulty/{ft}{el}"] = feature_acc[ft][el].mean().item()
                log_dict.update(difficulty)

                # log generated texts every iteration
                log_dict.update({"generation/table": wandb_generation_table})

                wandb.log(log_dict)

        _log(iter_num)
        model.train()
        return losses, accuracies

    # learning rate decay scheduler (cosine with warmup)
    def get_lr(it):
        # 1) linear warmup for warmup_iters steps
        if it < config.warmup_iters:
            return config.learning_rate * it / config.warmup_iters
        # 2) if it > lr_decay_iters, return min learning rate
        if it > config.lr_decay_iters:
            return config.min_lr
        # 3) in between, use cosine decay down to min learning rate
        decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
        return config.min_lr + coeff * (config.learning_rate - config.min_lr)

    # logging
    if config.wandb_log and master_process:
        import wandb
        wandb.login(key=config.wandb_key)
        wandb.init(project=config.wandb_project, name=config.wandb_run_name, config=dict(config))
        wandb_generation_table = wandb.Table(columns=["iter", "generated", "ground truth"], log_mode="INCREMENTAL")

    # training loop
    X, Y, M = train_data.get_batch() # fetch the very first batch
    t0 = time.time()
    local_iter_num = 0 # number of iterations in the lifetime of this process
    raw_model = model.module if ddp else model # unwrap DDP container if needed
    running_mfu = -1.0
    while True:

        # determine and set the learning rate for this iteration
        lr = get_lr(iter_num) if config.decay_lr else config.learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # evaluate the loss on train/val sets and write checkpoints
        if iter_num % config.eval_interval == 0 and master_process:
            losses, accuracies = eval_and_log(iter_num)
            print(f"step {iter_num}: val loss {losses['val']:.4f}, val acc {accuracies['val']:.4f}, mat acc {accuracies['mat_acc']:.4f}, dag acc {accuracies['dag_acc']:.4f}")

            if losses['val'] < best_val_loss or config.always_save_checkpoint:
                best_val_loss = losses['val']
                if iter_num > 0:
                    checkpoint = {
                        'model': raw_model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'model_args': model_args,
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                        'config': config,
                    }
                    print(f"saving checkpoint to {config.out_dir}")
                    torch.save(checkpoint, os.path.join(config.out_dir, 'ckpt.pt'))
        if iter_num == 0 and config.eval_only:
            break

        # forward backward update, with optional gradient accumulation to simulate larger batch size
        # and using the GradScaler if data type is float16
        for micro_step in range(config.gradient_accumulation_steps):
            if ddp:
                # in DDP training we only need to sync gradients at the last micro step.
                # the official way to do this is with model.no_sync() context manager, but
                # I really dislike that this bloats the code and forces us to repeat code
                # looking at the source of that context manager, it just toggles this variable
                model.require_backward_grad_sync = (micro_step == config.gradient_accumulation_steps - 1)
            with ctx:
                _, loss = model(X, Y, M)
                loss = loss / config.gradient_accumulation_steps # scale the loss to account for gradient accumulation
            # save tmp target & mask for alignment accuracy calculation
            # tgt_aln = Y.to("cpu")
            # mask_aln = M[:, :-1].to("cpu")
            # pred_aln = torch.argmax(logits, dim=-1).to("cpu")
            # backward pass, with gradient scaling if training in fp16
            scaler.scale(loss).backward()
            # immediately async prefetch next batch while model is doing the forward pass on the GPU
            X, Y, M = train_data.get_batch()
        # clip the gradient
        if config.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        # step the optimizer and scaler if training in fp16
        scaler.step(optimizer)
        scaler.update()
        # flush the gradients as soon as we can, no need for this memory anymore
        optimizer.zero_grad(set_to_none=True)

        # timing and logging
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if iter_num % config.log_interval == 0 and master_process:
            # get loss as float. note: this is a CPU-GPU sync point
            # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
            lossf = loss.item() * config.gradient_accumulation_steps
            if local_iter_num >= 5: # let the training loop settle a bit
                mfu = raw_model.estimate_mfu(config.batch_size * config.gradient_accumulation_steps, dt)
                running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
            # acc = aln_acc(pred_aln, tgt_aln, mask_aln.bool()).mean().item()
            print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")

            if config.wandb_log:
                wandb.log({
                    "iter": iter_num,
                    "train/loss": lossf,
                    # "train/acc": acc,
                    "lr": lr,
                    "mfu": running_mfu*100, # convert to percentage
                })
        iter_num += 1
        local_iter_num += 1

        # termination conditions
        if iter_num > config.max_iters:
            break

    # if ddp:
    #     destroy_process_group()


if __name__ == "__main__":
    config = resolve_config_from_cli()
    ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
    if ddp:
        init_process_group(backend=config.backend)
    train(config)

    if ddp:
        destroy_process_group()
