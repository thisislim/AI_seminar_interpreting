"""
Sample from a trained model
"""
import os
import re
import pickle
from contextlib import nullcontext

import tiktoken
from tqdm import tqdm
from omegaconf import OmegaConf

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model.transformer import GPTConfig, GPT

from toy_i2m.utils import TestDataset, collate_by_length
from utils.metric import aln_acc
from configurator import resolve_config_from_cli


def eval(config):
    base_dir = os.path.dirname(os.path.relpath(__file__))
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
    else:
        # if not ddp, we are running on a single gpu, and one process
        master_process = True
        seed_offset = 0
        ddp_world_size = 1
        device = config.device

    if master_process:
        print("Start Evaluation")
        # print config to check config object is set properly for eval
        print(OmegaConf.to_yaml(config))

    torch.manual_seed(config.seed + seed_offset)
    torch.cuda.manual_seed(config.seed + seed_offset)
    torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
    torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
    device_type = 'cuda' if 'cuda' in config.device else 'cpu' # for later use in torch.autocast
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[config.dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # model
    if config.init_from == 'resume':
        # init from a model saved in a specific directory
        out_dir = os.path.join(base_dir, config.out_dir)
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
    elif config.init_from.startswith('gpt2'):
        # init from a given GPT-2 model
        model = GPT.from_pretrained(config.init_from, dict(dropout=0.0))

    model.eval()
    model.to(device)
    if config.compile:
        model = torch.compile(model) # requires PyTorch 2.0 (optional)

    dset_name = config.eval_dataset if config.eval_dataset is not None else checkpoint['config']['dataset']
    data_dir = os.path.join(base_dir, 'data', dset_name)
    # look for the meta pickle in case it is available in the dataset folder
    load_meta = False
    stoi = None
    if config.init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']: # older checkpoints might not have these...
        meta_path = os.path.join(data_dir, 'meta.pkl')
        load_meta = os.path.exists(meta_path)
    if load_meta:
        print(f"Loading meta from {meta_path}...")
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        # TODO want to make this more general to arbitrary encoder/decoder schemes
        stoi, itos = meta['stoi'], meta['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
        # block_size = meta["tok_len"]
        if stoi == itos == 'gpt2':
            print("using GPT2 BPE tokenizer")
            enc = tiktoken.get_encoding("gpt2")
            encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
            decode = lambda l: enc.decode(l)
    else:
        # ok let's assume gpt-2 encodings by default
        print("No meta.pkl found, assuming GPT-2 encodings...")
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)

    # set max_new_tokens
    with open(os.path.join(data_dir, 'train.txt'), 'r') as f:
        train_txts = f.read()

    train_txts_filtered = train_txts.rstrip().split('Input:\n')[1:]
    # train_txts_filtered = [t if ('\n\n' not in t and '$' not in t) else '' for t in train_txts_filtered]
    max_new_tokens = max([len(t.split('Target:\n')[-1]) for t in train_txts_filtered])

    print('max_new_tokens:', max_new_tokens)

    print(f"Loading data from {data_dir}...")
    dataset = TestDataset(data_dir, "test", encode, device=device)
    # config.max_new_tokens = block_size - len(dataset[0][0])
    sampler = None
    if ddp:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=ddp_world_size, rank=ddp_local_rank, shuffle=False
        )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=config.batch_size, collate_fn=collate_by_length, sampler=sampler, shuffle=False
    )

    metrics = {
        "mat_acc": [],
    }
    decodings = {
        "pred": [],
        "pred_step": [],
        "target": []
    }

    # wandb logging
    if config.wandb_log and master_process:
        import wandb
        # only init wandb when run with eval.py
        if wandb.run is None:
            wandb.login(key=config.wandb_key)
            wandb.init(project=config.wandb_project, name=config.wandb_run_name, config=dict(config))

    # wrap model into DDP container
    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    with torch.no_grad():
        with ctx:
            for batch in tqdm(loader, desc="compute acc", disable=(not master_process)):
                for start, tgt in batch:
                    start = start.to(device)
                    if ddp:
                        pred = model.module.generate(start, max_new_tokens, temperature=config.temperature, top_k=config.top_k)
                    else:
                        pred = model.generate(start, max_new_tokens, temperature=config.temperature, top_k=config.top_k)

                    pred_steps = [decode(p) for p in pred.tolist()]
                    
                    mat_pred = [re.search(r'M=\[\[.*?\]\]', p).group(0)[2:] if re.search(r'M=\[\[.*?\]\]', p) else '' for p in pred_steps]
                    mat_tgt = [str(t) for t in tgt]
                    metrics["mat_acc"].append(aln_acc(mat_pred, mat_tgt))

                    decodings["pred"].extend(pred)
                    decodings["pred_step"].extend(pred_steps)
                    decodings["target"].extend([t.item() for t in tgt])

    metrics["mat_acc"] = torch.cat(metrics["mat_acc"])
            
    if ddp and ddp_world_size > 1:

        gather_mat_acc_tensors = [torch.zeros_like(metrics['mat_acc'], device=device) for _ in range(ddp_world_size)]
        torch.distributed.all_gather(gather_mat_acc_tensors, metrics['mat_acc'].to(device))
        metrics["mat_acc"] = torch.cat(gather_mat_acc_tensors).cpu()
            

        gather_preds = [None for _ in range(ddp_world_size)]
        gather_preds_steps = [None for _ in range(ddp_world_size)]
        gather_tgts = [None for _ in range(ddp_world_size)]
        torch.distributed.all_gather_object(gather_preds, decodings['pred'])
        torch.distributed.all_gather_object(gather_preds_steps, decodings['pred_step'])
        torch.distributed.all_gather_object(gather_tgts, decodings['target'])
        
        if master_process:
            decodings['pred'] = sum(gather_preds, [])
            decodings['pred_step'] = sum(gather_preds_steps, [])
            decodings['target'] = sum(gather_tgts, [])

    if master_process:
        print("matrix accuracy:", metrics["mat_acc"].mean().item())
        if config.wandb_log:
            wandb.run.log({
                "test/mat acc": metrics["mat_acc"].mean().item(),
            })

    if master_process:
        txt_dir = os.path.join(out_dir, "txts")
        os.makedirs(txt_dir, exist_ok=True)

        with open(os.path.join(txt_dir, "out_steps.txt"), "w") as f:
            for i, p_step in enumerate(decodings["pred_step"]):
                f.write(p_step+"\n")
                f.write("############\n")

if __name__ == "__main__":
    config = resolve_config_from_cli()
    config.eval_only = True

    ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
    if ddp:
        init_process_group(backend=config.backend)

    eval(config)

    if ddp:
        destroy_process_group()
