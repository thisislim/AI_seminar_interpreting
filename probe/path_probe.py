import os
import time
# import math
import pickle
from itertools import cycle
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
# from torch.nn.parallel import DistributedDataParallel as DDP
# from torch.distributed import init_process_group, destroy_process_group
from omegaconf import OmegaConf

from model.transformer import GPTConfig, GPT
from probe.model import ProbeConfig, PathProbe
from probe.utils import plot_poswise_err_profile

from utils.data import PathProbeDataset
from utils.interp import probing_forward_hook
from configurator import resolve_config_from_cli


def evaluate(probe_model, gpt_model, dataset, config):
    """
    Evaluate the probe model on a given dataset.

    Args:
        probe_model (nn.Module): The trained probe model.
        gpt_model (nn.Module): The pretrained GPT model.
        dataset (torch.utils.data.Dataset): The dataset to evaluate on.
        config (object): Configuration object containing evaluation parameters.

    Returns:
        float: The mean squared error loss over the dataset.
    """
    probe_model.eval()
    if gpt_model is not None:
        gpt_model.eval()

    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=False)
    total_loss = 0.0
    total_samples = 0

    loss_fn = torch.nn.MSELoss()
    probe_acc = []
    mat_acc = []
    gt_pred = dict(gt=list(), pred=list())
    with torch.no_grad():
        for prompt, tgt in loader:
            bsz = prompt.shape[0]
            prompt, tgt = prompt.to(config.device), tgt.to(config.device)
            
            # Get hidden states from GPT model
            if config.input_type != "baseline":
                hidden_state = probing_forward_hook(gpt_model, prompt)
            else: 
                hidden_state = prompt

            if config.input_type == "gram":
                hidden_state = hidden_state @ hidden_state.permute(0, 2, 1)

            # Get predictions from probe model
            pred = probe_model(hidden_state)
            probe_acc.append(torch.eq(torch.round(pred), tgt).float())
            mat_acc.append(torch.all(torch.eq(torch.round(pred), tgt), dim=list(range(1, pred.dim()))).float())

            # Compute loss
            loss = loss_fn(pred.view(bsz, -1), tgt.view(bsz, -1))
            total_loss += loss.item() * prompt.size(0)
            total_samples += prompt.size(0)

            gt_pred["gt"].append(tgt)
            gt_pred["pred"].append(torch.round(pred))

    plot_poswise_err_profile(torch.cat(gt_pred["gt"], dim=0).cpu(), torch.cat(gt_pred["pred"], dim=0).cpu(), config)
    mean_loss = total_loss / total_samples
    el_acc = torch.cat(probe_acc).cpu().mean().item()
    mat_acc = torch.cat(mat_acc).cpu().mean().item()
    print(f"Evaluation Loss: {mean_loss:.4f}")
    print(f"element acc: {el_acc}")
    print(f"matrix acc: {mat_acc}")
    if config.wandb_log:
        import wandb
        wandb.log({
            f"{config.probe_type}/test loss": mean_loss,
            f"{config.probe_type}/eliment acc": el_acc,
            f"{config.probe_type}/matrix acc": mat_acc,
        })

    return mean_loss

def probe(config):
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
    torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
    device_type = 'cuda' if 'cuda' in config.device else 'cpu' # for later use in torch.autocast
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[config.dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # load checkpoint
    ckpt_path = os.path.join(config.out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=config.device)

    # load pretrained model
    gptconf = GPTConfig(**checkpoint['model_args'])

    model = GPT(gptconf)
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)

    model.eval()
    model.to(config.device)
    if config.compile:
        model = torch.compile(model) # requires PyTorch 2.0 (optional)

    # look for the meta pickle in case it is available in the dataset folder
    load_meta = False
    stoi = None
    if 'config' in checkpoint and 'dataset' in checkpoint['config']: # older checkpoints might not have these...
        meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
        load_meta = os.path.exists(meta_path)
    if load_meta:
        print(f"Loading meta from {meta_path}...")
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        # TODO want to make this more general to arbitrary encoder/decoder schemes
        stoi, itos = meta['stoi'], meta['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
        block_size = meta["tok_len"] - 1
        seq_len = meta["seq_len"]

    dataset = PathProbeDataset(os.path.join('data', checkpoint['config']['dataset']), "train", stoi, config.probe_dash)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    # infinite iterator over the DataLoader
    loader_iter = cycle(loader)

    if not "ful" in config.task:
        block_size = (seq_len + 1)*2
    mat_size = dataset[0][-1].shape[0]

    # probe model
    probeconf = ProbeConfig(
        task=config.task,
        block_size=block_size,
        n_embed=gptconf.n_embd,
        h_embed=config.n_embed,
        dim_out=mat_size,
        layers=config.layers,
        activation=config.activation,
        vocab_size=len(stoi),
        roi_extend=config.roi_extend
        # n_head=gptconf.n_head if "rea" in config.task else 1,
    )
    probe_model = PathProbe.instantiate(probeconf, config.input_type)

    # add descriminators to probe_name
    act = "ao" if config.activation else "ax"
    dec = "do" if config.optim.decay > 0.0 else "dx"
    probe_dir = os.path.join(config.out_dir, "path_probe")
    os.makedirs(probe_dir, exist_ok=True)
    if config.probe_dash:
        config.probe_type = "dash"
        config.task = f"dsh-{config.task}" # override config.task for logging. OK since we're done configuring
        probe_name = f"p-{config.task}_l{config.layers}{act}{dec}"
    else:
        config.probe_type = "path"
        config.task = f"pth-{config.task}"
        probe_name = f"p-{config.task}_l{config.layers}{act}{dec}"

    config.probeconf = probeconf

    # logging
    if config.wandb_log:
        import wandb

        gpt_name = config.out_dir.split("/")[-1]
        config.wandb_run_name = f"{gpt_name}_{probe_name}"

        wandb.login(key=config.wandb_key)
        wandb.init(
            entity=config.wandb_entity,
            project=config.wandb_project, 
            name=config.wandb_run_name, 
            config=dict(config)
        )

    if config.eval_only:
        print("probe eval only")
        probe_sd = torch.load(os.path.join(probe_dir, f"{probe_name}.pt"), map_location=config.device)
        probe_model.load_state_dict(probe_sd)
        probe_model.to(config.device)
        test_set = PathProbeDataset(os.path.join('data', checkpoint['config']['dataset']), "test", stoi)
        evaluate(probe_model, model, test_set, config)
        exit()

    probe_model.to(config.device)
    probe_model.train()

    # loss & optimizer
    probe_loss = nn.MSELoss()
    optim_beta = (config.optim.beta1, config.optim.beta2)
    optimizer = torch.optim.AdamW(
        probe_model.parameters(), lr=config.optim.lr, betas=optim_beta, weight_decay=config.optim.decay
    )

    # Training loop
    iter_num = 0
    for iter_num in range(config.max_iters):
        t0 = time.time()
        prompt, mat = next(loader_iter)

        prompt, mat = prompt.to(config.device), mat.to(config.device)
        bsz = prompt.shape[0]
        with ctx:
            if config.input_type != "baseline":
                hidden_state = probing_forward_hook(model, prompt)
            else: 
                hidden_state = prompt

            if config.input_type == "gram":
                hidden_state = hidden_state @ hidden_state.permute(0, 2, 1)

            mat_pred = probe_model(hidden_state)
            loss = probe_loss(mat_pred.view(bsz, -1), mat.view(bsz, -1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        dt = time.time() - t0
        if iter_num % config.log_interval == 0:
            print(f"iter {iter_num}, loss: {loss.item():.4f}, time {dt*1000:.2f}ms")
            if config.wandb_log:
                wandb.log({
                    f"{config.probe_type}/iter": iter_num,
                    f"{config.probe_type}/train loss": loss.item(),
                    f"{config.probe_type}/lr": optimizer.param_groups[0]["lr"],
                })

        iter_num += 1

    # Save trained probe model
    torch.save(probe_model.state_dict(), os.path.join(probe_dir, f"{probe_name}.pt"))

    # evaluate
    test_set = PathProbeDataset(os.path.join('data', checkpoint['config']['dataset']), "test", stoi, config.probe_dash)
    evaluate(probe_model, model, test_set, config)


if __name__ == "__main__":
    config = resolve_config_from_cli()
    print(OmegaConf.to_yaml(config))
    assert hasattr(config, "input_type"), "No input type for path probe is given"
    probe(config)
