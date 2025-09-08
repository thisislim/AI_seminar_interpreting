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
    num_sample, num_op, p_nop = config.dataset.split('_')
    config.num_sample, config.num_op = int(num_sample), int(num_op)
    config.p_nop = float(p_nop.replace('nop', '').replace('p', '.'))
    p_end_nop = meta['p_end_nop']
    config.ratio = round(p_end_nop/(1-p_end_nop), 3)

    stoi, itos = meta['stoi'], meta['itos']
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    train_data = DataFetcher(data_dir, "train", config.block_size, config.batch_size, encode, device)
    val_data = DataFetcher(data_dir, "val", config.block_size, config.batch_size, encode, device)

    test_gen = GenerateDataset(data_dir, "test", encode, device=device)
    test_gen_loader = torch.utils.data.DataLoader(test_gen, batch_size=config.batch_size, 
                                                  collate_fn=collate_by_length, shuffle=True)
    test_gen_iter = cycle(test_gen_loader)

    train_gen = GenerateDataset(data_dir, "test", encode, device=device)
    train_gen_loader = torch.utils.data.DataLoader(train_gen, batch_size=config.batch_size,
                                              collate_fn=collate_by_length, shuffle=True)
    train_gen_iter = cycle(train_gen_loader)

    config.eval_iters = min(len(test_gen_loader), config.eval_iters)

    # set max_new_tokens
    with open(os.path.join(data_dir, 'train.txt'), 'r') as f:
        train_txts = f.read()

    max_new_tokens = max([len(''.join(t.split('>')[1:])) for t in train_txts.rstrip().split('\n')])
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
        best_val_loss = checkpoint['best_val_loss']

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
        per_step_acc = {s: [] for s in split_list}
        step_indices = {s: [] for s in split_list}
        accuracies = {s: [] for s in split_list}
        operations = {s: [] for s in split_list}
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
                    for start, tgt, op, step in batch:
                        out = model.generate(start, max_new_tokens, temperature=1.0, top_k=1)
                        decoding = [decode(p) for p in out.detach().cpu().tolist()]
                        # TODO compute accuracy for operation step
                        pred_step = [d.split('.')[-1].split('\n')[0].split('>')[1:] for d in decoding]
                        pred = [p[-1] if p else "" for p in pred_step]

                        # compute per-step accuracy
                        per_step_acc[split] += [
                            compute_acc(ps, gs) if len(ps) == len(gs) else torch.zeros(len(gs)) \
                                for ps, gs in zip(pred_step, step)
                        ]
                        step_indices[split] += [list(range(len(gs))) for gs in step]

                        # compute final answer accuracy
                        acc = compute_acc(pred, tgt)
                        accuracies[split].append(acc)
                        operations[split] += [parse_ops(o.item()) for o in op]

                        # orig = [decode(s).split('.')[-1].strip().replace('>', '') for s in start.detach().cpu().tolist()]
                        if config.wandb_log:
                            for d, t, a in zip(decoding, tgt, acc):
                                tmp_table[split].append([iter_num, d, t.item(), bool(a.item())])

        if config.wandb_log:
            for spl, tab in tmp_table.items():
                tab = random.sample(tab, 100)
                for row in tab:
                    wandb_generation_table[spl].add_data(*row)

        # concat and average metrics
        losses = torch.Tensor(losses).mean().item()
        for split in accuracies.keys():
            accuracies[split] = torch.cat(accuracies[split])
            # operations[split] = torch.cat(operations[split])

        def _log(iter_num):
            op_acc = {"train": {}, "val": {}}
            idx_acc = {"train": {}, "val": {}}
            op_map = {"n": "nop", "i": "ins", "d": "del", "s": "sub", "r": "rev"}
            for split, split_step_acc in per_step_acc.items():
                for indices, step_acc, step_op in zip(step_indices[split], split_step_acc, operations[split]):
                    for i, acc, op in zip(indices, step_acc.tolist(), step_op):
                        # log acc by operation flag
                        flag, pos = op
                        if flag not in op_acc[split].keys():
                            op_acc[split][flag] = []
                        op_acc[split][flag].append(acc)
                        # log acc by step idx
                        if i not in idx_acc[split].keys():
                            idx_acc[split][i] = []
                        idx_acc[split][i].append(acc)
                op_acc[split] = dict(sorted(op_acc[split].items()))
                op_log = [f"🟢 iter {iter_num} {split} →",]
                for flag in op_map.keys():
                    has_flag = op_acc[split].get(flag, False)
                    op_acc[split][flag] = torch.Tensor(op_acc[split][flag]).mean().item() if has_flag else float('-inf')
                    op_log.append(f"{op_map[flag]}: {op_acc[split][flag]:.4f}")
                print(' '.join(op_log))
                idx_log = [f"🔵 iter {iter_num} {split} →",]
                for idx in idx_acc[split].keys():
                    has_id = idx_acc[split].get(idx, False)
                    idx_acc[split][idx] = torch.Tensor(idx_acc[split][idx]).mean().item() if has_id else float('-inf')
                    idx_log.append(f"step idx{idx}: {idx_acc[split][idx]:.4f}")
                print(' '.join(idx_log))

            if config.wandb_log:
                log_dict = {
                    "iter": iter_num,
                    "val/loss": losses,
                    "train/accuracy": accuracies["train"].mean().item(),
                    "val/accuracy": accuracies["val"].mean().item()
                }
                ops_log = dict()
                for split in op_acc.keys():
                    for flag in op_map.keys():
                        ops_log[f"operation-{split}/{op_map[flag]}"] = op_acc[split][flag]
                log_dict.update(ops_log)

                idx_log = dict()
                for split, idx_spl_acc in idx_acc.items():
                    for idx in idx_spl_acc.keys():
                        idx_log[f"step idx-{split}/step{idx}"] = idx_spl_acc[idx]
                log_dict.update(idx_log)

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
            "train": wandb.Table(columns=["iter", "generated", "ground truth", "is_correct"], log_mode="INCREMENTAL"), 
            "val": wandb.Table(columns=["iter", "generated", "ground truth", "is_correct"], log_mode="INCREMENTAL")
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
            print(f"step {iter_num}: val loss {val_loss:.4f}, val acc {accuracies['val']:.4f}")

            if val_loss < best_val_loss or config.always_save_checkpoint:
                best_val_loss = val_loss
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

    test_acc, test_ops = [], []
    test_step_acc, test_indices = [], []
    if config.wandb_log:
        test_gen_table = wandb.Table(columns=["iter", "generated", "ground truth", "is_correct"])
    for i, test_batch in enumerate(test_gen_loader):
        # generate test set
        for start, tgt, op, step in test_batch:
            out = model.generate(start, max_new_tokens, temperature=1.0, top_k=1)
            decoding = [decode(p) for p in out.detach().cpu().tolist()]
            pred_step = [d.split('.')[-1].split('\n')[0].split('>')[1:] for d in decoding]
            pred = [p[-1] if p else "" for p in pred_step]

            # compute per-step accuracy
            test_step_acc += [
                compute_acc(ps, gs) if len(ps) == len(gs) else torch.zeros(len(gs)) \
                    for ps, gs in zip(pred_step, step)
            ]
            test_indices += [list(range(len(gs))) for gs in step]

            acc = compute_acc(pred, tgt)
            test_acc.append(acc)
            test_ops += [parse_ops(o.item()) for o in op]

            # orig = [decode(s).split('.')[-1].strip().replace('>', '') for s in start.detach().cpu().tolist()]
            if config.wandb_log:
                for d, t, a in zip(decoding, tgt, acc):
                    test_gen_table.add_data(iter_num, d, t.item(), bool(a.item()))

    # concat and average metrics
    test_acc = torch.cat(test_acc)

    test_acc_ops = {}
    test_acc_idx = {}
    op_map = {"n": "nop", "i": "ins", "d": "del", "s": "sub", "r": "rev"}
    for indices, step_acc, step_ops in zip(test_indices, test_step_acc, test_ops):
        for i, acc, op in zip(indices, step_acc.tolist(), step_ops):
            # log acc by operation flag
            flag, pos = op
            if flag not in test_acc_ops.keys():
                test_acc_ops[flag] = []
            test_acc_ops[flag].append(acc)
            # log acc by step idx
            if i not in test_acc_idx.keys():
                test_acc_idx[i] = []
            test_acc_idx[i].append(acc)
    test_acc_ops = dict(sorted(test_acc_ops.items()))
    test_acc_idx = dict(sorted(test_acc_idx.items()))
    
    def _log_eval():
        print(f"✅ Test Accuracy: {test_acc.mean().item()}")
        op_log = []
        for flag in op_map.keys():
            has_flag = test_acc_ops.get(flag, False)
            test_acc_ops[flag] = torch.Tensor(test_acc_ops[flag]).mean().item() if has_flag else float('-inf')
            op_log.append(f"{op_map[flag]}: {test_acc_ops[flag]:.4f}")
        print(' '.join(op_log))
        idx_log = []
        for idx in test_acc_idx.keys():
            has_id = test_acc_idx.get(idx, False)
            test_acc_idx[idx] = torch.Tensor(test_acc_idx[idx]).mean().item() if has_id else float('-inf')
            idx_log.append(f"step idx{idx}: {test_acc_idx[idx]:.4f}")
        print(' '.join(idx_log))

        if config.wandb_log:
            log_dict = {
                "test/accuracy": test_acc.mean().item(),
            }
            ops_log = dict()
            for flag in op_map.keys():
                ops_log[f"test/op-{op_map[flag]}"] = test_acc_ops[flag]
            log_dict.update(ops_log)

            idx_log = dict()
            for idx in test_acc_idx.keys():
                idx_log[f"test/step_id{idx}"] = test_acc_idx[idx]
            log_dict.update(idx_log)

            # log generated texts every iteration

            log_dict.update({f"test/generation": test_gen_table})

            wandb.log(log_dict, step=iter_num)

    _log_eval()
    if config.wandb_log:
        wandb.finish()



if __name__ == "__main__":
    config = resolve_config_from_cli()
    main(config)
