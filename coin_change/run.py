import os
import time
import math
import random
import pickle
from contextlib import nullcontext
from itertools import cycle

import torch
import torch.nn.functional as F

from omegaconf import OmegaConf

from model.transformer import GPTConfig, GPT
from .toy_utils import *
from configurator import resolve_config_from_cli


def main(config):
    # various inits, derived attributes, I/O setup
    # if not ddp, we are running on a single gpu, and one process
    base_dir = os.path.dirname(os.path.relpath(__file__))

    master_process = True
    seed_offset = 0
    ddp_world_size = 1
    device = config.device

    if master_process:
        print(OmegaConf.to_yaml(config))

    tokens_per_iter = config.gradient_accumulation_steps * ddp_world_size * config.batch_size * config.block_size
    print(f"tokens per iteration will be: {tokens_per_iter:,}")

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

    # load data
    data_dir = os.path.join(base_dir, 'data', config.dataset)

    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (from {data_dir})")

    # update for convenient filtering in wandb
    num_sample, set_size, s_digit, t_digit = config.dataset.split('_')[1:]
    config.num_sample, config.set_size = int(num_sample), int(set_size)
    config.s_digit = int(s_digit.replace('c', ''))
    config.t_digit = int(t_digit.replace('t', ''))

    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    train_data = DataFetcher(data_dir, "train", config.block_size, config.batch_size, encode, device)
    val_data = DataFetcher(data_dir, "val", config.block_size, config.batch_size, encode, device)

    test_gen = SubsetSumGenDataset(data_dir, "test", encode, device=device)
    test_gen_loader = torch.utils.data.DataLoader(test_gen, batch_size=config.batch_size, 
                                                  collate_fn=collate_by_length, shuffle=True)
    test_gen_iter = cycle(test_gen_loader)

    train_gen = SubsetSumGenDataset(data_dir, "test", encode, device=device)
    train_gen_loader = torch.utils.data.DataLoader(train_gen, batch_size=config.batch_size,
                                              collate_fn=collate_by_length, shuffle=True)
    train_gen_iter = cycle(train_gen_loader)

    config.eval_iters = min(len(test_gen_loader), config.eval_iters)

    # set max_new_tokens
    with open(os.path.join(data_dir, 'train.txt'), 'r') as f:
        train_txts = f.read()

    config.is_cot = "cot" in config.dataset
    if not config.is_cot:
        max_new_tokens = max([len(t.split('=')[-1]) for t in train_txts.split('\n')])
    else:
        max_new_tokens = max([len(t.split('Target:\n')[-1]) for t in train_txts.split('\n\n')])
    print('max_new_tokens:', max_new_tokens)

    iter_num = 0
    best_val_loss = 1e9
    best_val_acc = -1e9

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
        vocab_size=meta_vocab_size,
        rotary=True if config.rotary else False,
        pos_emb=config.pos_emb,
        dropout=config.dropout
    )

    if config.init_from == 'scratch':
        # init a new model from scratch
        print("Initializing a new model from scratch")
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
        best_val_acc = checkpoint['best_val_acc']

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

    # helps estimate an arbitrarily accurate loss over either split using many batches
    @torch.no_grad()
    def eval_and_log(iter_num):
        model.eval()
        split_list = ["train", "val"]
        table_accuracies = {s: [] for s in split_list}
        accuracies = {s: [] for s in split_list}
        tmp_table = {s: [] for s in split_list}

        losses = []

        # for i, test_batch in enumerate(test_gen_loader):
        for _ in range(config.eval_iters):
            batch_splits = {"train": next(train_gen_iter), "val": next(test_gen_iter)}
            # validation loss
            X, Y = val_data.get_batch()
            with ctx:
                logits, loss = model(X, Y)
                losses.append(loss.item())
                
                for split, batch in batch_splits.items():
                    # generate test set
                    for start, tgt, tab_gt in batch:
                        out = model.generate(start, max_new_tokens, temperature=1.0, top_k=1)
                        decoding = [decode(p) for p in out.detach().cpu().tolist()]

                        # TODO maybe add some metrics to evaluate reasoning steps?
                        # pred_step = [d.split('.')[-1].split('\n')[0].split('>')[1:] for d in decoding]
                        if not config.is_cot:
                            pred = [d.split('\n')[0].split('>')[-1].strip() for d in decoding]
                            tab_acc = torch.Tensor([float("-inf") for _ in pred])
                        else:
                            all_pred_step = [d.split('\n\n')[0].split("Target:\n")[-1].split('.\n') for d in decoding]
                            pred = [p[-1] for p in all_pred_step]  # last step is the final answer
                            tab_pred = [p[0] for p in all_pred_step]
                            # compute subset table accuracy (intermediate step)
                            tab_acc = compute_acc(tab_pred, tab_gt)

                        # compute final answer accuracy
                        acc = compute_acc(pred, tgt)
                        accuracies[split].append(acc)
                        table_accuracies[split].append(tab_acc)

                        # orig = [decode(s).split('.')[-1].strip().replace('>', '') for s in start.detach().cpu().tolist()]
                        if config.wandb_log:
                            for d, t, ta, a in zip(decoding, tgt, tab_acc, acc):
                                # manage tab acc type for io format
                                ta = bool(ta.item()) if ta.item() != float("-inf") else None 
                                tmp_table[split].append([iter_num, d, t.item(), ta, bool(a.item())])

        if config.wandb_log:
            for spl, tab in tmp_table.items():
                tab = random.sample(tab, 10)
                for row in tab:
                    wandb_generation_table[spl].add_data(*row)

        # concat and average metrics
        losses = torch.Tensor(losses).mean().item()
        for split in accuracies.keys():
            accuracies[split] = torch.cat(accuracies[split])
            table_accuracies[split] = torch.cat(table_accuracies[split]) if table_accuracies[split] else None

        def _log(iter_num):
            tab_acc = {"train": {}, "val": {}}

            for split, tab_acc in table_accuracies.items():
                print(f"🟢 iter {iter_num} {split} → table acc: {tab_acc.mean().item()}")

            if config.wandb_log:
                log_dict = {
                    "iter": iter_num,
                    "val/loss": losses,
                    "train/accuracy": accuracies["train"].mean().item(),
                    "val/accuracy": accuracies["val"].mean().item()
                }
                for split, tab_acc in table_accuracies.items():
                    log_dict.update({f"{split}/table_acc": tab_acc.mean().item()})

                # log generated texts 
                # due to increment limit of wandb table, log no more than 100 times.
                log_counter = config.max_iters // config.eval_interval
                tab_log_interval = config.eval_interval if log_counter < 100 else config.max_iters // 100
                if iter_num & tab_log_interval == 0:
                    for split, tab in wandb_generation_table.items():
                        log_dict.update({f"generation/{split}": tab})

                wandb.log(log_dict, step=iter_num)
        _log(iter_num)

        for split, acc in accuracies.items():
            accuracies[split] = acc.mean().item()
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
        wandb_generation_table = {
            "train": wandb.Table(
                columns=["iter", "generated", "ground truth", "tab_correct", "final_correct"],
                log_mode="INCREMENTAL"
            ),
            "val": wandb.Table(
                columns=["iter", "generated", "ground truth", "tab_correct", "final_correct"],
                log_mode="INCREMENTAL"
            )
        }

    # training loop
    X, Y = train_data.get_batch() # fetch the very first batch
    t0 = time.time()
    local_iter_num = 0 # number of iterations in the lifetime of this process
    raw_model = model # unwrap DDP container if needed
    while True:

        # determine and set the learning rate for this iteration
        lr = get_lr(iter_num) if config.decay_lr else config.learning_rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # evaluate the loss on train/val sets and write checkpoints
        if iter_num % config.eval_interval == 0 and master_process:
            val_loss, accuracies = eval_and_log(iter_num)
            val_acc = accuracies["val"]
            print(f"- step {iter_num}: val loss {val_loss:.4f}, val acc {val_acc:.4f}")

            # save checkpoint at least something improves
            if val_acc > best_val_acc or val_loss < best_val_loss or config.always_save_checkpoint:
                best_val_acc = val_acc
                if iter_num > 0:
                    checkpoint = {
                        'model': raw_model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'model_args': model_args,
                        'iter_num': iter_num,
                        'best_val_acc': best_val_acc,
                        'config': config,
                    }
                    print(f"saving checkpoint to {out_dir}")
                    torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
        if iter_num == 0 and config.eval_only:
            break

        # forward backward update, with optional gradient accumulation to simulate larger batch size
        # and using the GradScaler if data type is float16
        for micro_step in range(config.gradient_accumulation_steps):
            with ctx:
                _, loss = model(X, Y)
                loss = loss / config.gradient_accumulation_steps # scale the loss to account for gradient accumulation
            # save tmp target & mask for alignment accuracy calculation

            # backward pass, with gradient scaling if training in fp16
            scaler.scale(loss).backward()
            # immediately async prefetch next batch while model is doing the forward pass on the GPU
            X, Y = train_data.get_batch()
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
            # acc = aln_acc(pred_aln, tgt_aln, mask_aln.bool()).mean().item()
            print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms")

            if config.wandb_log:
                wandb.log({
                    "iter": iter_num,
                    "train/loss": lossf,
                    # "train/acc": acc,
                    "lr": lr,
                }, step=iter_num)
        iter_num += 1
        local_iter_num += 1

        # termination conditions
        if iter_num > config.max_iters:
            break
    
    # --- test --------------------
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, weights_only=False, map_location=device)
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    test_acc, test_tab_acc = [], []
    test_step_acc, test_indices = [], []
    if config.wandb_log:
        test_gen_table = wandb.Table(columns=["iter", "generated", "ground truth", "tab_correct", "final_correct"])
    for i, test_batch in enumerate(test_gen_loader):
        # generate test set
        for start, tgt, tab_gt in test_batch:
            out = model.generate(start, max_new_tokens, temperature=1.0, top_k=1)
            decoding = [decode(p) for p in out.detach().cpu().tolist()]
            if not config.is_cot:
                pred = [d.split('\n')[0].split('>')[-1].strip() for d in decoding]
                tab_acc = torch.Tensor([float("-inf") for _ in pred])
            else:
                all_pred_step = [d.split('\n\n')[0].split("Target:\n")[-1].split('.\n') for d in decoding]
                pred = [p[-1] for p in all_pred_step]  # last step is the final answer
                tab_pred = [p[0] for p in all_pred_step]
                # compute subset table accuracy (intermediate step)
                tab_acc = compute_acc(tab_pred, tab_gt)
                # pred = [d.split('\n\n')[0].split('.\n')[-1] for d in decoding]

            acc = compute_acc(pred, tgt)
            test_acc.append(acc)
            test_tab_acc.append(tab_acc)

            if config.wandb_log:
                for d, t, ta, a in zip(decoding, tgt, tab_acc, acc):
                    ta = bool(ta.item()) if ta.item() != float("-inf") else None # manage None type for io type
                    test_gen_table.add_data(iter_num, d, t.item(), ta, bool(a.item()))

    # concat and average metrics
    test_acc = torch.cat(test_acc)
    test_tab_acc = torch.cat(test_tab_acc)

    def _log_test():
        print(f"✅ Test Results\nAccuracy: {test_acc.mean().item()}\nTable Accuracy: {test_tab_acc.mean().item()}")
        if config.wandb_log:
            log_dict = {
                "test/accuracy": test_acc.mean().item(),
                "test/tab_acc": test_tab_acc.mean().item()
            }
            # log table of generated texts
            log_dict.update({f"test/generation": test_gen_table})
            wandb.log(log_dict, step=iter_num)

    _log_test()
    if config.wandb_log:
        wandb.finish()



if __name__ == "__main__":
    config = resolve_config_from_cli()
    main(config)
