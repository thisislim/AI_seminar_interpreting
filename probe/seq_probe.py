import os
import time
# import math
import pickle
from itertools import cycle
from contextlib import nullcontext
import numpy as np

import torch
from torch.nn import functional as F
# from torch.nn.parallel import DistributedDataParallel as DDP
# from torch.distributed import init_process_group, destroy_process_group
from omegaconf import OmegaConf

from model.transformer import GPTConfig, GPT
from probe.model import ProbeConfig, SeqProbe

from utils.data import SeqProbeDataset
from utils.interp import probing_forward_hook
from utils.metric import aln_acc
from configurator import resolve_config_from_cli


def evaluate(probe_model, gpt_model, dataset, config, itos):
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

    loss_fn = F.cross_entropy
    probe_acc = []
    decodings = {
        "prompt": [],
        "pred": [],
        "target": []
    }
    decode = lambda l: ''.join([itos[i] for i in l])
    with torch.no_grad():
        for prompt, tgt, mask in loader:
            bsz = prompt.shape[0]
            prompt, tgt, mask = prompt.to(config.device), tgt.to(config.device), mask.to(config.device)
            
            # Get hidden states from GPT model
            if gpt_model is not None:
                hidden_state = probing_forward_hook(gpt_model, prompt)
            else:
                hidden_state = prompt

            # Get predictions from probe model
            logits = probe_model(hidden_state)
            pred = torch.argmax(logits, dim=-1)
            probe_acc.append(aln_acc(pred, tgt, mask.bool()))
            loss = loss_fn(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=9)
            total_loss += loss.item() * prompt.size(0)
            total_samples += prompt.size(0)

            decodings["prompt"].extend([decode(prompt[i].tolist()) for i in range(tgt.shape[0])])
            decodings["pred"].extend([decode(pred[i].tolist()) for i in range(tgt.shape[0])])
            decodings["target"].extend([decode(tgt[i].tolist()) for i in range(tgt.shape[0])])

    mean_loss = total_loss / total_samples
    test_acc = torch.cat(probe_acc).cpu().mean().item()
    print(f"Evaluation Loss: {mean_loss:.4f}")
    print(f"sequence acc: {torch.cat(probe_acc).cpu().mean().item()}")
    if config.wandb_log:
        import wandb
        wandb.log({
            f"{config.probe_type}/test loss": mean_loss,
            f"{config.probe_type}/test acc": test_acc,
        })

    txt_dir = os.path.join(config.out_dir, "p-txts")
    os.makedirs(txt_dir, exist_ok=True)
    wrong_file = os.path.join(txt_dir, "wrong.txt")
    correct_file = os.path.join(txt_dir, "correct.txt")

    # Open both files once and write to them based on the condition
    with open(wrong_file, "w") as wrong_f, open(correct_file, "w") as out_f:
        for i, ptxt in enumerate(decodings["pred"]):
            pad_pos = decodings['target'][i].find("[")  # Find the first "[" position

            # Determine which file to write to
            target_file = wrong_f if torch.cat(probe_acc, dim=0)[i] == 0 else out_f

            # Write the extracted sequences and alignments
            target_file.write(f"{decodings['prompt'][i]}\n")
            target_file.write(f"pred:{ptxt[:pad_pos]}\n")
            target_file.write(f"tgt: {decodings['target'][i][:pad_pos]}\n")
            target_file.write("------------\n")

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

    dataset = SeqProbeDataset(
        config.task, 
        os.path.join('data', checkpoint['config']['dataset']), 
        "train", 
        stoi,
        config.tgt_start_idx,
        config.substr_size)

    loader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    # infinite iterator over the DataLoader
    loader_iter = cycle(loader)

    hidden_size = (int(checkpoint['config']['dataset'].split("align")[-1]) + 1)*2
    dim_out = dataset.substr_size
    if "all" in config.task and dataset.tgt_type == "a1a2":
        dim_out = dataset[0][1].shape[0]

    # probe model
    probeconf = ProbeConfig(
        task=config.task,
        block_size=hidden_size,
        n_embed=gptconf.n_embd,
        h_embed=config.n_embed,
        dim_out=dim_out,
        layers=config.layers,
        activation=config.activation,
        vocab_size=len(stoi),
        roi_extend=config.roi_extend
    )
    probe_model = SeqProbe.instantiate(probeconf)

    # add descriminators to probe_name
    act = "ao" if config.activation else "ax"
    dec = "do" if config.optim.decay > 0.0 else "dx"
    probe_name = f"p-{config.task}-r{config.roi_extend}-{config.tgt_start_idx}-s{config.substr_size}-l{config.layers}{act}{dec}"

    if not hasattr(config, "probe_type"):
        config.probe_type = f"seq-{config.task[-3:]}-{config.tgt_start_idx}"

    config.probeconf = probeconf
    config.tgt_type = dataset.tgt_type
    config.tgt_start = dataset.start_idx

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
        probe_sd = torch.load(os.path.join(config.out_dir, f"{probe_name}.pt"), map_location=config.device)
        probe_model.load_state_dict(probe_sd)
        probe_model.to(config.device)
        test_set = SeqProbeDataset(config.task, os.path.join('data', checkpoint['config']['dataset']), "test", stoi)
        evaluate(probe_model, model, test_set, config, itos)
        exit()

    probe_model.to(config.device)
    probe_model.train()

    # loss & optimizer
    probe_loss = F.cross_entropy
    optim_beta = (config.optim.beta1, config.optim.beta2)
    optimizer = torch.optim.AdamW(
        probe_model.parameters(), lr=config.optim.lr, betas=optim_beta, weight_decay=config.optim.decay
    )

    # Training loop
    iter_num = 0
    for iter_num in range(config.max_iters):
        t0 = time.time()
        prompt, mat, _ = next(loader_iter)
        prompt, mat = prompt.to(config.device), mat.to(config.device)
        bsz = prompt.shape[0]
        with ctx:
            hidden_state = probing_forward_hook(model, prompt)
            mat_pred = probe_model(hidden_state)
            loss = probe_loss(mat_pred.view(-1, mat_pred.size(-1)), mat.view(-1), ignore_index=9)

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
    torch.save(probe_model.state_dict(), os.path.join(config.out_dir, f"{probe_name}.pt"))

    # evaluate
    test_set = SeqProbeDataset(
        config.task, 
        os.path.join('data', checkpoint['config']['dataset']), 
        "test", 
        stoi,
        config.tgt_start_idx,
        config.substr_size)
    evaluate(probe_model, model, test_set, config, itos)


if __name__ == "__main__":
    config = resolve_config_from_cli()
    print(OmegaConf.to_yaml(config))
    probe(config)
