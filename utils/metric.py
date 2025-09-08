import os

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt
import seaborn as sns

from utils.sequence import extract_alignment


def rmse(pred, target):
    err = pred - target
    err = err[err!=float('-inf')]
    return torch.sqrt(torch.mean(torch.square(err))).item()

def kl_div(pred, target, num_bins=30):
    """
    Computes the KL divergence between predicted and target score distributions,
    after filtering out any occurrences of float('-inf').
    
    Args:
    - pred (torch.Tensor): 1D tensor of predicted scores, dtype=int.
    - target (torch.Tensor): 1D tensor of target scores, dtype=int.
    - num_bins (int): Number of bins to use for histogram calculation.
    
    Returns:
    - kl_div (float): The computed KL divergence between the two distributions.
    """

    # Filter out float('-inf') from pred and target. If all elements were filtered out, return KLD 0.0
    pred = pred[pred != float('-inf')]
    target = target[target != float('-inf')]
    if pred.numel() == 0 or target.numel() == 0:
        return 0.0

    # Compute histograms for pred and target with `num_bins` bins
    pred_hist = torch.histc(pred.float(), bins=num_bins, min=pred.min().float(), max=pred.max().float())
    target_hist = torch.histc(target.float(), bins=num_bins, min=target.min().float(), max=target.max().float())

    # Add a small epsilon to avoid log(0) and division by zero
    epsilon = 1e-10 
    # Normalize histograms to obtain probability distributions
    pred_probs = pred_hist / pred_hist.sum() + epsilon
    target_probs = target_hist / target_hist.sum() + epsilon

    div = F.kl_div(pred_probs.log(), target_probs, reduction='batchmean')
    return div.numpy()

def aln_acc(pred, target, mask=None):
    # """
    # Args:
    #     pred: token idx predicted by model. (B, N)
    #     target: target label. (B, N)
    #     mask: compute accuracy where mask is True. Defaults to None.

    # Returns:
    #     acc: Tensor. 1 at correctly predicted position. (B,)
    # """
    # if mask is not None:
    #     acc = [torch.eq(pred[i][m], target[i][m]).float() for i, m in enumerate(mask)]
    # else:
    #     acc = [torch.eq(pred[i], target[i]).float() for i in range(0, target.shape[0])]

    # # wrap list of tensors to tensor
    # acc = torch.Tensor([a.mean() for a in acc])
    # return (1 == acc).float()
    # print(type(pred), type(target))
    acc = [float(p == t) for p, t in zip(pred, target)]
    return torch.Tensor(acc)

def approx_aln_score(aln1, aln2, match=5, mismatch=-4, gap_cost=-5):
    if not len(aln1) == len(aln2) or (aln1, aln2) == ('', ''):
        return float('-inf')
    score = 0
    for tok1, tok2 in zip(aln1, aln2):
        if tok1 == '-' or tok2 == '-':
            score += gap_cost
        elif tok1 == tok2:
            score += match
        else:
            score += mismatch
    return score

def aln_os(aln1, aln2, similarity_matrix, gap_token_idx, gap_open, gap_extend):
    """
    Calculate alignment score based on the similarity matrix and gap penalties.
    Args:
        aln1: first alignment sequence (Tensor of token IDs)
        aln2: second alignment sequence (Tensor of token IDs)
        similarity_matrix: similarity matrix where matrix[i][j] gives similarity between vocab[i] and vocab[j]
        gap_penalty: the penalty for aligning a token with a gap
        gap_token_idx: index of the gap token in the vocab
    Returns: 
        alignment score (float)
    """
    # return -inf if model failed to generate alignment
    if (aln1, aln2) == (None, None) or not len(aln1) == len(aln2):
        return float("-inf")

    # Initialize the score tensor
    score = 0
    gap = False # Track whether we are in a gap

    for token1, token2 in zip(aln1, aln2):
        # Apply gap penalty if either token is a gap
        if token1 == gap_token_idx or token2 == gap_token_idx:
            if not gap:
                score += gap_open
                gap = True
            else:
                score += gap_extend
        else:
            gap = False
            # Get similarity score from the matrix
            score += similarity_matrix[token1, token2]

    return score

def get_aligned_score(prompts, vocab, similarity_matrix="ednafull", gap_penalty=-5):
    """
    Wrapper function to calculate align score from aligned output.
    Args:
        prompts: the predicted sequence (Tensor of token IDs) (B, L)
        vocab: dictionary mapping token strings to their corresponding token IDs (including gap token `'-'`)
        similarity_matrix: a tensor containing similarity scores between tokens
        gap_penalty: a penalty for aligning a gap `'-'`
    Returns: 
        a tuple of the form (pred_alignment_score, target_alignment_score)
    """
    gap_token_idx = vocab['-']
    # define similarity matrix
    if similarity_matrix == 'ednafull':
        similarity_matrix = torch.ones([len(vocab), len(vocab)]) * -2
        similarity_matrix[:4, :4] = torch.tensor([[5, -4, -4, -4], [-4, 5, -4 , -4], [-4, -4, 5, -4], [-4, -4, -4, 5]])

    score = []
    for prompt in prompts:
        # Extract alignments from pred and target
        aln = extract_alignment(prompt, vocab)
        # Compute alignment scores
        score.append(
            aln_os(*aln, similarity_matrix, gap_token_idx, gap_penalty, gap_penalty)
        )

    return torch.Tensor(score)

def plot_aln_error(pred: torch.Tensor, target: torch.Tensor, save_dir='./', T=1.0):
    """
    Plots the softmax-weighted histogram of alignment errors (pred - target) using numpy.histogram.

    Args:
    - pred (torch.Tensor): 1D tensor of predicted alignment scores.
    - target (torch.Tensor): 1D tensor of target alignment scores.
    - save_dir (str): Directory to save the plot.
    - T (float): Temperature scaling factor for softmax (dist / T).
    """

    # Calculate error and filter out invalid values
    err = (pred - target)
    err = err[err != float('-inf')]

    # Use numpy.histogram to calculate histogram frequencies and bin edges
    hist, bin_edges = np.histogram(err, bins=60, density=False)

    # Normalize the histogram to get a probability distribution
    hist = hist / np.sum(hist)
    if not np.isclose(np.sum(hist), 1.0):
        print(f"Warning: Histogram integral does not sum to 1. Integral is {np.sum(hist)}")

    # Apply softmax with temperature scaling (dist / T)
    softmax_hist = np.exp(hist / T) / np.sum(np.exp(hist / T))  # Softmax calculation

    # Calculate bin centers for plotting
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Plot the softmax-weighted distribution
    plt.figure(figsize=(10, 6))
    sns.lineplot(x=bin_centers, y=softmax_hist, color='purple', label=f'Softmax-Weighted (T={T})', lw=2)
    sns.histplot(err, bins=60, kde=False, stat='probability', alpha=0.3, color='gray', label='Original Histogram')

    # Add titles and labels
    plt.title("Softmax-Weighted Distribution of Alignment Errors")
    plt.xlabel("Error (Pred - Target)")
    plt.ylabel("Probability")
    plt.legend()

    # Save the plot
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'aln_error_softmax_histogram.png'))
    plt.close()

def plot_histogram(data, title, xlabel, ylabel, labels, colors, save_path, xlim=None):
    """
    Helper function to plot and save histograms.
    
    Args:
    - data (list of lists): List of data lists to plot.
    - title (str): Title of the plot.
    - xlabel (str): Label for the x-axis.
    - ylabel (str): Label for the y-axis.
    - labels (list of str): List of labels for the data.
    - colors (list of str): List of colors for the data.
    - save_path (str): Path to save the plot.
    - xlim (tuple): Tuple specifying the x-axis range (min, max).
    """
    plt.figure(figsize=(10, 6))
    for d, label, color in zip(data, labels, colors):
        sns.histplot(d, label=label, color=color, kde=True, bins=60, alpha=0.6)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    if xlim:
        plt.xlim(xlim)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_aln_score_dist(pred: torch.Tensor, target: torch.Tensor, save_dir='./', wrong_only=False):
    """
    Plots the distribution of alignment scores for predicted and target values.
    
    Args:
    - pred (torch.Tensor): 1D tensor of predicted alignment scores.
    - target (torch.Tensor): 1D tensor of target alignment scores.
    - save_dir (str): Directory to save the plot.
    - wrong_only (bool): If True, only plot the scores where predictions are wrong.
    """
    # Filter out invalid values
    pred = pred[pred != float('-inf')]
    target = target[target != float('-inf')]

    # Determine the x-axis range
    x_min = min(pred.min().item(), target.min().item()) if len(pred) != 0 else target.min().item()
    x_max = max(pred.max().item(), target.max().item()) if len(pred) != 0 else target.min().item()
    padding = (x_max - x_min) * 0.05  # 5% padding
    xlim = (x_min - padding, x_max + padding)

    if wrong_only:
        # Classify wrong cases
        wrong_cases = {"eq": {"pred": [], "target": []},
                       "gt": {"pred": [], "target": []},
                       "lt": {"pred": [], "target": []}}
        for ps, ts in zip(pred, target):
            if ts == ps:
                wrong_cases["eq"]["pred"].append(ps.item())
                wrong_cases["eq"]["target"].append(ts.item())
            elif ps > ts:
                wrong_cases["gt"]["pred"].append(ps.item())
                wrong_cases["gt"]["target"].append(ts.item())
            else:
                wrong_cases["lt"]["pred"].append(ps.item())
                wrong_cases["lt"]["target"].append(ts.item())

        sym_map = {"eq": "=", "gt": ">", "lt": "<"}
        # Plot and save wrong case distributions separately
        for key in wrong_cases:
            data = wrong_cases[key]

            plot_histogram(
                data=[data["pred"], data["target"]],
                title=f"predict align score {sym_map[key]} target align score",
                xlabel="Alignment Score",
                ylabel="Frequency",
                labels=["eq: Predicted", "eq: Target"],
                colors=["blue", "orange"],
                save_path=os.path.join(save_dir, f'wrong_aln_score_dist_{key}'),
                xlim=xlim
            )

    else:
        # Compute KL divergence between pred and target
        divergence = kl_div(pred, target, num_bins=60)

        # Convert tensors to numpy arrays for compatibility with seaborn
        pred = pred.cpu().numpy()
        target = target.cpu().numpy()

        # Plot the distributions using seaborn
        plot_histogram(
            data=[pred, target],
            title=f"Distribution of Alignment Scores (KL Divergence: {divergence:.4f})",
            xlabel="Alignment Score",
            ylabel="Frequency",
            labels=["Predicted", "Target"],
            colors=["blue", "orange"],
            save_path=os.path.join(save_dir, 'aln_score_dist.png'),
            xlim=xlim
        )
