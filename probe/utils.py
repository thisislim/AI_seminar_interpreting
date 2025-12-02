import os
import torch


def plot_poswise_err_profile(ground_truth, prediction, config):
    """
    Computes & plot the position-wise error rates for binary matrix probing.
    
    Args:
        ground_truth (torch.tensor): The ground truth binary matrix (B x L x L).
        prediction (torch.tensor): The predicted binary matrix (B x L x L).
    
    Returns:
        tuple: (fn_rate, fp_rate), where:
            - fn_rate is a tensor of false negative rates (1 predicted as 0) per position.
            - fp_rate is a tensor of false positive rates (0 predicted as 1) per position.
    """
    gt_positives = (ground_truth == 1).to(torch.float64)
    gt_negatives = (ground_truth == 0).to(torch.float64)

    print("\nground truth 1")
    print(gt_positives.sum(dim=[0]).to(torch.int))
    print("ground truth 0")
    print(gt_negatives.sum(dim=[0]).to(torch.int))

    false_positives = torch.logical_and(ground_truth == 0, prediction == 1).int()
    false_negatives = torch.logical_and(ground_truth == 1, prediction == 0).int()

    print("FN 1 \u2192 0")
    print(false_negatives.sum(dim=[0]))
    print("FP 0 \u2192 1")
    print(false_positives.sum(dim=[0]))

    fp_rate = false_positives.sum(dim=[0]) / (1e-5 + gt_negatives.sum(dim=[0])) # FP / (FP + TN)
    fn_rate = false_negatives.sum(dim=[0]) / (1e-5 + gt_positives.sum(dim=[0])) # FN / (FN + TP)

    from matplotlib import pyplot as plt
    import seaborn as sns
    # tensor shape for dynamic figure scaling
    fig_width = fp_rate.shape[-1]

    # dash probe plot
    if fp_rate.dim() == 1 and fn_rate.dim() == 1:
        fp_rate = fp_rate.unsqueeze(0)
        fn_rate = fn_rate.unsqueeze(0)

        annot_kws = {"rotation": 45, "fontsize": 20}
        fig, axes = plt.subplots(2, 2, figsize=(fig_width, fig_width/2.5),
                                 gridspec_kw={"width_ratios": [fig_width, 0.4]},  # Right column for color bar
                                 sharex=False, sharey=False)
        sns.heatmap(fn_rate, annot=True, fmt='.4f', ax=axes[0, 0], cbar_ax=axes[0, 1], annot_kws=annot_kws)
        axes[0, 0].set_title("FN 1 \u2192 0", fontsize=20)
        axes[0, 0].set_yticks([])
        axes[0, 0].set_yticklabels([])

        # Plot second heatmap (Row 2) with shared color bar
        sns.heatmap(fp_rate, annot=True, fmt='.4f', ax=axes[1, 0], cbar_ax=axes[1, 1], annot_kws=annot_kws)
        axes[1, 0].set_title("FP 0 \u2192 1", fontsize=20)
        axes[1, 0].set_yticks([])
        axes[1, 0].set_yticklabels([])

    # path probe plot
    else:
        annot_kws = {"fontsize": fig_width*1.4}
        fig, axes = plt.subplots(1, 3, figsize=(fig_width*2, fig_width), 
                                 gridspec_kw={"width_ratios":[fig_width, fig_width,  fig_width/20]})
        sns.heatmap(fn_rate, square=True, annot=True, fmt='.4f', ax=axes[0], cbar=False, annot_kws=annot_kws)
        axes[0].set_title("FN 1 \u2192 0", fontsize=fig_width*2)
        sns.heatmap(fp_rate, square=True, annot=True, fmt='.4f', ax=axes[1], cbar_ax=axes[2], annot_kws=annot_kws)
        axes[1].set_title("FP 0 \u2192 1", fontsize=fig_width*2)
        # axes[2].set_position([1, 0.2, 0.02, 0.6])

    act = "ao" if config.activation else "ax"
    dec = "do" if config.optim.decay > 0.0 else "dx"
    probe_dir = os.path.join(config.out_dir, "path_probe")
    os.makedirs(probe_dir, exist_ok=True)
    probe_name = f"p-{config.task}_l{config.layers}{act}{dec}"
    plt.tight_layout()
    plt.savefig(os.path.join(probe_dir, probe_name))
    if config.wandb_log:
        import wandb
        wandb.log({
            f"{config.probe_type}/poswise error rate": wandb.Image(f"{os.path.join(probe_dir, probe_name)}.png"),
        })
    
    return fn_rate, fp_rate
