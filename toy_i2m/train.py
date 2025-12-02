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
import time
import math
import pickle
from contextlib import nullcontext
from itertools import cycle
from collections import defaultdict

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from omegaconf import OmegaConf

from model.transformer import GPTConfig, GPT
from toy_i2m.utils import DataFetcher, TestDataset, collate_by_length
from toy_i2m.utils import generate_align_batch_in_train, log_mat_cell_acc_heatmap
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
    
    base_dir = os.path.dirname(os.path.relpath(__file__))
    out_dir = os.path.join(base_dir, config.out_dir)
    if master_process:
        os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(config.seed + seed_offset)
    torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
    torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
    device_type = 'cuda' if 'cuda' in config.device else 'cpu' # for later use in torch.autocast
    # note: float16 data type will automatically use a GradScaler
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[config.dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # data loader
    data_dir = os.path.join(base_dir, 'data', config.dataset)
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

        config.seq_len = meta['seq_len']
        # set block_size to tok_len NOTE remove when ids are concatenated.
        config.block_size = meta['tok_len'] - 1 if config.loss_scheme == 'loot' else config.block_size

    # data loader
    train_data = DataFetcher(data_dir, "train", config.block_size, config.batch_size, encode, device)
    val_data = DataFetcher(data_dir, "val",  config.block_size, config.batch_size, encode, device)

    test_dset = TestDataset(data_dir, "test", encode, device=device)
    test_loader = torch.utils.data.DataLoader(test_dset,
                                              batch_size=config.batch_size,
                                              collate_fn=collate_by_length,
                                              shuffle=True)
    test_loader_iter = cycle(test_loader)

    # set max_new_tokens
    with open(os.path.join(data_dir, 'train.txt'), 'r') as f:
        train_txts = f.read()

    train_txts_filtered = train_txts.rstrip().split('Input:\n')[1:]
    max_new_tokens = max([len(t.split('Target:\n')[-1]) for t in train_txts_filtered])

    print('max_new_tokens:', max_new_tokens)

    iter_num = 0
    best_val_loss = 1e9

    # save yaml config to local
    if master_process:
        with open(os.path.join(out_dir, "config.yaml"), "w") as yf:
            OmegaConf.save(config=config, f=yf)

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
        print(f"Resuming training from {out_dir}")
        # resume training from a checkpoint.
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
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
            "mat_loss": [],
        }
        metrics = {
            "mat_acc": [],
            "mat_cell_acc": [],
        }
        
        metrics_attn = defaultdict(list)

        for k in range(config.eval_iters):
            X, Y, M = val_data.get_batch()
            # max_new_tokens = max([len(y.item()) for y in Y])
            with ctx:
                logits, loss = model(X, Y, M)                   
                test_batch = next(test_loader_iter)
                for start, tgt in test_batch:
                    # just generate with temperature=1.0 , top_k=1 in train.py
                    # This is equivalent to torch.argmax

                    if ddp:
                        decoding, accuracies = generate_align_batch_in_train(
                            model.module, start, tgt, max_new_tokens, 
                            decoder=decode, 
                            device=device,
                            temperature=1.0, 
                            top_k=1, 
                        )
                    else:
                        decoding, accuracies = generate_align_batch_in_train(
                            model, start, tgt, max_new_tokens, 
                            decoder=decode, 
                            device=device,
                            temperature=1.0, 
                            top_k=1, 
                        )
                    for key, val in accuracies.items():
                        metrics[key].append(val)

                    # if attn_avg_batch is not None:
                    #     for attn_name, attn_val in attn_avg_batch.items():
                    #         # ensure we convert to a Python float
                    #         metrics_attn[attn_name].append(
                    #             attn_val.item() if hasattr(attn_val, 'item') else float(attn_val)
                    #         )

            part_losses["mat_loss"].append(loss.item())

        if config.wandb_log:
            for d, t in zip(decoding, tgt):
                wandb_generation_table.add_data(iter_num, d, t.item())

        losses[split] = torch.Tensor(part_losses["mat_loss"]).mean().item()
        metrics['mat_acc'] = torch.cat(metrics["mat_acc"])
        accuracies[split] = metrics['mat_acc'].mean().item()

        wandb_img = None
        
        if len(metrics["mat_cell_acc"]) > 0:
            try:
                cell_acc_tensor = torch.stack(metrics["mat_cell_acc"], dim=0)  # (B, H, W)
                mean_cell_acc = cell_acc_tensor.mean(dim=0)  # (H, W)
                wandb_img = log_mat_cell_acc_heatmap(mean_cell_acc.detach().cpu().numpy(), step=iter_num)
            except Exception as e:
                print(f"[WARN] mat_cell_acc aggregation failed: {e}")

        # if attn_avg_batch is not None:
        #     attn_circuit = {}
        #     for attn_name, vals in metrics_attn.items():
        #         # assume attn_name is a tuple: (query_region, key_region, layer)
        #         q_region, k_region, layer = attn_name
        #         log_key = f"attn/{q_region}-{k_region}_layer{layer}"
        #         attn_circuit[log_key] = sum(vals) / len(vals)
        # else:
        #     attn_circuit = None

        def _log(iter_num):

            if config.wandb_log:
                log_dict = {
                    "iter": iter_num,
                    "val/mat_loss": losses['val'],
                    "val/mat_acc": accuracies['val'],
                }
                # log attention circuit
                # if attn_circuit is not None:
                #     log_dict.update(attn_circuit)
                # log generated texts every iteration
                log_dict.update({"generation/table": wandb_generation_table})
                if wandb_img is not None:
                    log_dict.update({"mat_cell_acc/heatmap": wandb_img})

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
            print(f"step {iter_num}: val mat loss {losses['val']:.4f}, val mat acc {accuracies['val']:.4f}")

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
                    print(f"saving checkpoint to {out_dir}")
                    torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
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
