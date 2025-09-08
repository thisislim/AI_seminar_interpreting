"""
Sample from a trained model
"""
import os
import re
import pickle
from contextlib import nullcontext

import numpy as np
import tiktoken
import json
from tqdm import tqdm
from matplotlib import pyplot as plt
from omegaconf import OmegaConf
import Levenshtein

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from model.transformer import GPTConfig, GPT

from utils.data import TestDataset, collate_by_length
from utils.metric import aln_acc, approx_aln_score, get_aligned_score, rmse, plot_aln_score_dist, plot_aln_error
from utils.sequence import extract_decoded_seq_aln
from configurator import resolve_config_from_cli
from prep.align_reason_simple import get_matrices, trace_matrix_to_dag

def write_alignment(f_handler, ps, ts, s1, s2, pa1, pa2, ta1, ta2):
    """
    Write alignment information with dynamic spacing to a file.

    Args:
        f: File object to write the output.
        ps: Predicted alignment score.
        ts: Target alignment score.
        s1: Sequence 1.
        s2: Sequence 2.
        pa1: Predicted alignment for Sequence 1.
        pa2: Predicted alignment for Sequence 2.
        ta1: Target alignment for Sequence 1.
        ta2: Target alignment for Sequence 2.
    """
    # Determine the spacing dynamically based on the sequence lengths
    s1_len = len(s1)
    p_len = len(f"p: ({ps})")
    t_len = len(f"t: ({ts})")
    spacing_between = len("s1: ")

    if p_len > t_len:
        f_handler.write(f"s1: {s1} p: ({ps}) a1: {pa1}\n")
        f_handler.write(f"s2: {s2} {' ' * p_len} a2: {pa2}\n")
        f_handler.write(f"{' ' * (p_len - t_len + spacing_between + s1_len)} t: ({ts}) a1: {ta1}\n")
        f_handler.write(f"{' ' * (1 + p_len + spacing_between + s1_len)} a2: {ta2}\n")
    elif p_len < t_len:
        f_handler.write(f"s1: {s1} p: ({ps}){' ' * (t_len - p_len)} a1: {pa1}\n")
        f_handler.write(f"s2: {s2} {' ' * t_len} a2: {pa2}\n")
        f_handler.write(f"{' ' * (spacing_between + s1_len)} t: ({ts}) a1: {ta1}\n")
        f_handler.write(f"{' ' * (1 + t_len + spacing_between + s1_len)} a2: {ta2}\n")
    else:
        # Default case when p_len == t_len
        f_handler.write(f"s1: {s1} p: ({ps}) a1: {pa1}\n")
        f_handler.write(f"s2: {s2} {' ' * p_len} a2: {pa2}\n")
        f_handler.write(f"{' ' * (spacing_between + s1_len)} t: ({ts}) a1: {ta1}\n")
        f_handler.write(f"{' ' * (1 + p_len + spacing_between + s1_len)} a2: {ta2}\n")
    f_handler.write("------------\n")

def divide_inexact_aln_case(pscore, tscore, ptext, ttext):
    """
    divide inexact alignments by score cases eq: (ps == ts), gt: (ps > ts), lt: (ps < ts)
    """
    catg = {
        "eq": [],
        "gt": [],
        "lt": [],
    }

    for ps, ts, pt, tt in zip(pscore, tscore, ptext, ttext):

        s1, s2, ta1, ta2 = extract_decoded_seq_aln(tt)
        _, _, pa1, pa2 = extract_decoded_seq_aln(pt)
        ca = dict(ps = ps, ts = ts, s1=s1, s2=s2, pa1=pa1, pa2=pa2, ta1=ta1, ta2=ta2)

        if ts == ps:
            catg["eq"].append(ca)
        elif ps > ts:
            catg["gt"].append(ca)
        else:
            catg["lt"].append(ca)

    return catg

def get_inexact_aln_stats(data):
    counts = {k: len(data[k]) for k in data.keys()}
    total_count = sum([counts[k] for k in counts.keys()])

    # Calculate percentages
    ratio = {key: (counts[key] / total_count) * 100 if total_count > 0 else 0 for key in counts}

    # Log summary
    print(f"Total inexact alignment entries: {total_count}")
    for key in counts.keys():
        print(f"wrong_{key}: {counts[key]} ({ratio[key]:.2f}%)")

    # Return counts and percentages if needed for further processing
    return {
        "wrong": {
            "total_count": total_count,
            "eq": {"count": counts["eq"], "percentage": ratio["eq"]},
            "gt": {"count": counts["gt"], "percentage": ratio["gt"]},
            "lt": {"count": counts["lt"], "percentage": ratio["lt"]}
        }
    }

def eval(config):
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
        ckpt_path = os.path.join(config.out_dir, 'ckpt.pt')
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
    data_dir = os.path.join('data', dset_name)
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

    # check whether it's scratchpad data
    use_reason = False
    reason_simple = False
    if 'reason' in data_dir:
        use_reason = True
        if 'simple' in data_dir:
            reason_simple = True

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

    print(f"Loading data from {data_dir}...")
    dataset = TestDataset(data_dir, device=device)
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
        "aln_acc": [],
        "aln_score": {
            "pred": [],
            "target": []
        },
        "mat_acc": [],
        "dag_acc": [],
    }
    features = {
        "edit": [],
        "ngap": [],
        "scr": [],
    }
    feature_acc = {k:{} for k in features.keys()}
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

                    if use_reason:
                        if reason_simple:
                            seqs = [(str(t).replace('-', '').split(', ')) for t in tgt]
                            pred = [p.split('.\n')[-1].split('\n')[0] for p in pred_steps]
                            mat_pred = [re.search(r'M=\[\[.*?\]\]', p).group(0)[2:] if re.search(r'M=\[\[.*?\]\]', p) else '' for p in pred_steps]
                            dag_pred = [re.search(r'D=\[\[.*?\]\]', p).group(0)[2:] if re.search(r'D=\[\[.*?\]\]', p) else '' for p in pred_steps]
                            
                            mat_tgt = []
                            dag_tgt = []
                            for i in range(len(seqs)):
                                M, D = get_matrices(seqs[i][0], seqs[i][1])
                                M = [[int(e) for e in row] for row in M]
                                D = trace_matrix_to_dag(D)
                                D = [[f"{e:03b}" for e in row] for row in D]
                                rows = [f"[{', '.join(row)}]" for row in D]
                                D = f"[{', '.join(rows)}]"
                            
                                mat_tgt.append(str(M))
                                dag_tgt.append(D)
                            # log mat_acc & dag_acc to check the reasoning process is valid.
                            # dag_acc is logged if it's not nodag dataset
                            metrics["mat_acc"].append(aln_acc(mat_pred, mat_tgt))
                            metrics["dag_acc"].append(aln_acc(dag_pred, dag_tgt)) if 'nodag' not in dset_name else None

                    else:
                        seqs = [(str(t).replace('-', '').split(',')) for t in tgt]
                        pred = [p.split('>')[-1].split('$')[0].split('\n')[0] for p in pred_steps]

                    metrics["aln_acc"].append(aln_acc(pred, tgt))
                    features["edit"].append(torch.Tensor([Levenshtein.distance(*s) for s in seqs]))
                    features["ngap"].append(torch.Tensor([t.item().count('-')//2 for t in tgt]))
                    features["scr"].append(torch.Tensor(
                        [approx_aln_score(*map(str.strip, t.item().split(','))) for t in tgt]
                    ))

                    # TODO FIX comments to fit changed implementation.
                    # pred_aln = get_aligned_score(y, stoi, gap_penalty=-5)
                    # metrics["aln_score"]["pred"].append(pred_aln)
                    # metrics["aln_score"]["target"].append(tscore)

                    decodings["pred"].extend(pred)
                    decodings["pred_step"].extend(pred_steps)
                    decodings["target"].extend([t.item() for t in tgt])

    metrics["aln_acc"] = torch.cat(metrics["aln_acc"])
    features["edit"] = torch.cat(features["edit"])
    features["ngap"] = torch.cat(features["ngap"])
    features["scr"] = torch.cat(features["scr"])
    if use_reason:
        metrics["mat_acc"] = torch.cat(metrics["mat_acc"])
        metrics["dag_acc"] = (torch.cat(metrics["dag_acc"]) if 'nodag' not in dset_name else torch.tensor([]))
    else:
        metrics["mat_acc"] = torch.tensor([])
        metrics["dag_acc"] = torch.tensor([])
        
    if ddp and ddp_world_size > 1:
        gather_acc_tensors = [torch.zeros_like(metrics['aln_acc'], device=device) for _ in range(ddp_world_size)]
        torch.distributed.all_gather(gather_acc_tensors, metrics['aln_acc'].to(device))
        metrics["aln_acc"] = torch.cat(gather_acc_tensors).cpu()

        for ft in features.keys():
            ft_gather_tensors = [torch.zeros_like(features[ft], device=device) for _ in range(ddp_world_size)]
            torch.distributed.all_gather(ft_gather_tensors, features[ft].to(device))
            features[ft] = torch.cat(ft_gather_tensors).cpu()

        if use_reason:
            gather_mat_acc_tensors = [torch.zeros_like(metrics['mat_acc'], device=device) for _ in range(ddp_world_size)]
            torch.distributed.all_gather(gather_mat_acc_tensors, metrics['mat_acc'].to(device))
            metrics["mat_acc"] = torch.cat(gather_mat_acc_tensors).cpu()
            
            gather_dag_acc_tensors = [torch.zeros_like(metrics['dag_acc'], device=device) for _ in range(ddp_world_size)]
            torch.distributed.all_gather(gather_dag_acc_tensors, metrics['dag_acc'].to(device))
            metrics["dag_acc"] = torch.cat(gather_dag_acc_tensors).cpu()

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
        print("alignment accuracy:", metrics["aln_acc"].mean().item())

        for ft in features.keys():
            print(f"accuracy by {ft}")
            features[ft] = features[ft].to(torch.int32).tolist()
            for i, el in enumerate(features[ft]):
                if el not in feature_acc[ft].keys():
                    feature_acc[ft][el] = []
                feature_acc[ft][el].append(metrics['aln_acc'][i])
            feature_acc[ft] = dict(sorted(feature_acc[ft].items()))
            
            for el in feature_acc[ft].keys():
                feature_acc[ft][el] = torch.Tensor(feature_acc[ft][el])
                print(f"{ft}={el}:", feature_acc[ft][el].mean().item())

        if use_reason:
            print("matrix accuracy:", metrics["mat_acc"].mean().item())
            dag_val = (metrics["dag_acc"].mean().item() if 'nodag' not in dset_name else "N/A")
            print(f"dag matrix accuracy:{dag_val}")

    # metrics["aln_score"]["pred"] = torch.cat(metrics["aln_score"]["pred"])
    # metrics["aln_score"]["target"] = torch.cat(metrics["aln_score"]["target"])
    # print("alignment score RMSE:", rmse(metrics["aln_score"]["pred"], metrics["aln_score"]["target"]))
        if config.wandb_log:
            if use_reason:
                wandb.run.log({
                    "test/aln acc": metrics["aln_acc"].mean().item(),
                    "test/mat acc": metrics["mat_acc"].mean().item(),
                    "test/dag acc": metrics["dag_acc"].mean().item() if 'nodag' not in dset_name else None,
                })
            else:
                wandb.run.log({
                    "test/acc": metrics["aln_acc"].mean().item(),
                    # "test/aln score rmse": rmse(metrics["aln_score"]["pred"], metrics["aln_score"]["target"]),
                })
            for ft in feature_acc.keys():
                for el in feature_acc[ft]:
                    wandb.run.log({
                        f"test/{ft}{el}": feature_acc[ft][el].mean().item()
                    })

    # # plot alignment error (all cases: exact and wrong alignments)
    # plot_aln_error(metrics["aln_score"]["pred"], metrics["aln_score"]["target"], config.out_dir)
    # plot_aln_score_dist(metrics["aln_score"]["pred"], metrics["aln_score"]["target"], config.out_dir)

    if master_process:
        txt_dir = os.path.join(config.out_dir, "txts")
        os.makedirs(txt_dir, exist_ok=True)

        # save generated alignment to out.txt
        with open(os.path.join(txt_dir, "out.txt"), "w") as f:
            for i, palns in enumerate(decodings["pred"]):
                ta1, ta2 = decodings['target'][i].split(',')
                ta1 = ta1.strip()
                ta2 = ta2.strip()
                s1, s2 = ta1.replace('-', ''), ta2.replace('-', '')
                if ',' in palns:
                    try:
                        pa1, pa2 = palns.split(',')
                    except:
                        pa1, pa2 = palns, ''
                else:
                    pa1, pa2 = palns, ''
                pa1 = pa1.strip()
                pa2 = pa2.strip()

                score = approx_aln_score(ta1, ta2)
                score_hat = approx_aln_score(pa1, pa2)

                f.write(f"$ p={score_hat} / t={score}\n")
                f.write(f"s1: {s1}\ns2: {s2}\np1: {pa1}\np2: {pa2}\nt1: {ta1}\nt2: {ta2}\n\n")

    #         # Extract sequences and alignments
    #         _, _, pa1, pa2 = extract_decoded_seq_aln(ptxt)
    #         s1, s2, ta1, ta2 = extract_decoded_seq_aln(decodings['target'][i])

    #         write_alignment(
    #             f,
    #             metrics["aln_score"]["pred"][i],
    #             metrics["aln_score"]["target"][i], 
    #             s1, s2, pa1, pa2, ta1, ta2
    #         )

        # save inexact alignments texts & stats
        if 0 in metrics["aln_acc"]:
            acc = metrics["aln_acc"] # just for readability
            # pscore = metrics["aln_score"]["pred"][acc != 1]
            # tscore = metrics["aln_score"]["target"][acc != 1]
            ptext = np.array(decodings["pred"])[acc != 1]
            ptext_steps = np.array(decodings["pred_step"])[acc != 1]
            ttext = np.array(decodings["target"])[acc != 1]
            with open(os.path.join(txt_dir, "wrong.txt"), "w") as f:
                for palns, talns in zip(ptext, ttext):
                    ta1, ta2 = talns.split(',')
                    ta1 = ta1.strip()
                    ta2 = ta2.strip()
                    s1, s2 = ta1.replace('-', ''), ta2.replace('-', '')
                    if ',' in palns:
                        try:
                            pa1, pa2 = palns.split(',')
                        except:
                            pa1, pa2 = palns, ''
                    else:
                        pa1, pa2 = palns, ''
                    pa1 = pa1.strip()
                    pa2 = pa2.strip()

                    score = approx_aln_score(ta1, ta2)
                    score_hat = approx_aln_score(pa1, pa2)

                    f.write(f"$ p={score_hat} / t={score}\n")
                    f.write(f"s1: {s1}\ns2: {s2}\np1: {pa1}\np2: {pa2}\nt1: {ta1}\nt2: {ta2}\n\n")
            
            with open(os.path.join(txt_dir, "wrong_steps.txt"), "w") as f:
                for i, pall in enumerate(ptext_steps):
                    f.write(pall+"\n")
                    f.write("############\n")

        # save all generation steps to out_steps.txt
        if use_reason:
            with open(os.path.join(txt_dir, "out_steps.txt"), "w") as f:
                for i, p_step in enumerate(decodings["pred_step"]):
                    f.write(p_step+"\n")
                    f.write("############\n")

            # save inexact DAG matrix texts & stats if DAG is in scratchpad
            if config.eval_dataset is not None and 'nodag' not in config.eval_dataset:
                if 0 in metrics["dag_acc"]:
                    acc = metrics["dag_acc"] # just for readability
                    ptext_steps = np.array(decodings["pred_step"])[acc != 1]
                    ttext = np.array(decodings["target"])[acc != 1]
                    with open(os.path.join(txt_dir, "wrong_dag.txt"), "w") as f:
                        for i, pall in enumerate(ptext_steps):
                            dag_pred = re.search(r'D=\[\[.*?\]\]', pall).group(0)[2:] if re.search(r'D=\[\[.*?\]\]', pall) else ''
                            talns = ttext[i]
                            ta1, ta2 = talns.split(',')
                            ta1 = ta1.strip()
                            ta2 = ta2.strip()
                            s1, s2 = ta1.replace('-', ''), ta2.replace('-', '')
                            _, D = get_matrices(s1, s2)
                            D = trace_matrix_to_dag(D)
                            D = [[f"{e:03b}" for e in row] for row in D]
                            rows = [f"[{', '.join(row)}]" for row in D]
                            dag_tgt = f"[{', '.join(rows)}]"

                            f.write(f"pred:\n{dag_pred}\n")
                            f.write(f"tgt:\n{dag_tgt}\n")
                            f.write("############\n")

    #     inexact_catg = divide_inexact_aln_case(pscore, tscore, ptext, ttext)
    #     stats_dict = get_inexact_aln_stats(inexact_catg)

    #     stats_dict["exact"] = {
    #         "total_count": len(decodings["pred"]) - stats_dict["wrong"]["total_count"]
    #     }

    #     # write inexact alignments to each text file
    #     for case in inexact_catg.keys():
    #         with open(os.path.join(txt_dir, f"wrong_{case}.txt"), "w") as txt_handle:
    #             for item in inexact_catg[case]:
    #                 write_alignment(
    #                     txt_handle,
    #                     item["ps"], item["ts"],
    #                     item["s1"], item["s2"],
    #                     item["pa1"], item["pa2"],
    #                     item["ta1"], item["ta2"]
    #                 )

    #     with open(os.path.join(config.out_dir, "stat.json"), "w") as json_file:
    #         json.dump(stats_dict, json_file, indent=2, ensure_ascii=False)
        
    #     # plot alignment error (wrong alignments)
    #     plot_aln_score_dist(pscore, tscore, config.out_dir, wrong_only=True)

    # if ddp:
    #     destroy_process_group()



if __name__ == "__main__":
    config = resolve_config_from_cli()
    config.eval_only = True

    ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
    if ddp:
        init_process_group(backend=config.backend)

    eval(config)

    if ddp:
        destroy_process_group()
