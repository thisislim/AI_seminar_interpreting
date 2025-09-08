from itertools import product
from functools import partial
from multiprocessing import Pool
import re
from random import shuffle
from collections import defaultdict

import numpy as np
from tqdm import tqdm
from Bio import pairwise2


DNA = {
    0 : 'A', 
    1 : 'C', 
    2 : 'G', 
    3 : 'T', 
}

def transform(seq, vocab):   
    L = []
    for s in seq:
        L.append(vocab[s])
    return L

def generate_seq(seq_len):
    qseq = "".join(transform(np.random.randint(0, len(DNA), [seq_len]), DNA))
    sseq = "".join(transform(np.random.randint(0, len(DNA), [seq_len]), DNA))
    return (qseq, sseq)

def generate_seq_varlen(seq_len):
    qseq = "".join(transform(np.random.randint(0, len(DNA), [np.random.randint(1, seq_len+1)]), DNA))
    sseq = "".join(transform(np.random.randint(0, len(DNA), [np.random.randint(1, seq_len+1)]), DNA))
    return (qseq, sseq)

# generate sequence in exhaustive manner
def generate_seq_exh(seq_len):
    alphabets = DNA.values()
    return [(''.join(qseq), ''.join(sseq)) for qseq, sseq in product(product(alphabets, repeat=seq_len), repeat=2)]

# generate length varying sequence in exhaustive manner
def generate_seq_exh_varlen(seq_len):
    alphabets = DNA.values()
    products = [''.join(seq) for i in range(1, seq_len+1) for seq in product(alphabets, repeat=i)]
    return list(product(products, repeat=2))

def pairwise_align(args, gap_penalty, is_reverse=False, is_joint=False):
    qseq, sseq = args
    aln = pairwise2.align.globalms(qseq, sseq, 5, -4, gap_penalty, gap_penalty)[0]
    qaln, saln = aln.seqA, aln.seqB
    if is_reverse:
        qaln, saln = aln.seqA[::-1], aln.seqB[::-1]
    data = dict(seq1=qseq, seq2=sseq, aln1=qaln, aln2=saln, score=aln.score)
    if is_joint:
        aln = [''.join(toks) for toks in zip(qaln, saln)]
    return data

def generate_aln(opts, seq_len, npair=5, gap_penalty=5, nthreads=-1):
    # dataset generating options
    is_fixlen = "v" not in opts # fixed length
    is_exhaustive = "e" in opts # exhaustive method
    is_reverse = False    # reversed alignment
    is_joint = "j" in opts      # joint generation

    if is_exhaustive:
        print("Exhaustive sequence generation...")
        seq_pairs = generate_seq_exh(seq_len) if is_fixlen else generate_seq_exh_varlen(seq_len)
    else:
        print("Random sequence generation...")
        seq_pairs = [generate_seq(seq_len) if is_fixlen else generate_seq_varlen(seq_len) for _ in range(npair)]

    try:
        # multiprocessing
        with Pool(nthreads) as p:
            aln_pairs = list(
                tqdm(
                    p.imap(partial(pairwise_align, gap_penalty=gap_penalty, is_reverse=is_reverse), seq_pairs),
                    total=len(seq_pairs),
                    desc="Processing Alignments"
                )
            )
    except:
        # single thread
        aln_pairs = list(
            pairwise_align(pair, gap_penalty=gap_penalty, is_reverse=is_reverse) for pair in tqdm(
                seq_pairs, 
                total=len(seq_pairs), 
                desc="Processing Alignments"
            ) 
        )
    return aln_pairs

def encode_copy(line, vocab):
    q = [vocab[c] for c in line[0]]
    s = [vocab[c] for c in line[1]]
    return [vocab["[BOS]"], *q, vocab["[SEP]"], *s, vocab["[ALN]"], *q, vocab["[SEP]"], *s, vocab["[EOS]"]]

def encode_aln(line, vocab, is_joint=False):
    q = [vocab[c] for c in line["seq1"]]
    s = [vocab[c] for c in line["seq2"]]
    if is_joint:
        alnj = [''.join(toks) for toks in zip(line["aln1"], line["aln2"])]
        alnj = [vocab[c] for c in alnj]
        return [vocab["[BOS]"], *q, vocab["[SEP]"], *s, vocab["[ALN]"], *alnj, vocab["[EOS]"]]
    else:
        qa = [vocab[c] for c in line["aln1"]]
        sa = [vocab[c] for c in line["aln2"]]
        return [vocab["[BOS]"], *q, vocab["[SEP]"], *s, vocab["[ALN]"], *qa, vocab["[SEP]"], *sa, vocab["[EOS]"]]

def encode_aln_pad_between(line, vocab, max_seq_len, max_aln_len, is_joint=False):
    q = pad([vocab[c] for c in line["seq1"]], max_seq_len, vocab["[PAD]"])
    s = pad([vocab[c] for c in line["seq2"]], max_seq_len, vocab["[PAD]"])
    if is_joint:
        alnj = [''.join(toks) for toks in zip(line["aln1"], line["aln2"])]
        alnj = pad([vocab[c] for c in alnj], max_aln_len, vocab["[PAD]"])
        return [vocab["[BOS]"], *q, vocab["[SEP]"], *s, vocab["[ALN]"], *alnj, vocab["[EOS]"]]
    else:
        qa = pad([vocab[c] for c in line["aln1"]], max_aln_len, vocab["[PAD]"])
        sa = pad([vocab[c] for c in line["aln2"]], max_aln_len, vocab["[PAD]"])
        return [vocab["[BOS]"], *q, vocab["[SEP]"], *s, vocab["[ALN]"], *qa, vocab["[SEP]"], *sa, vocab["[EOS]"]]

def pad(enc, max_len, pad_idx):
    enc += [pad_idx] * (max_len - len(enc))
    return enc

# pad encodings with [PAD] token id.
def pad_encodings(encodings, max_len, pad_idx):
    for ids in encodings:
        ids += [pad_idx] * (max_len - len(ids))
    return encodings

def get_loss_mask(enc, vocab, aln_tok='>', delim_tok='$'):
    mask = [0]*len(enc)
    aln_idx = enc.index(vocab[aln_tok]) 
    eos_idx = enc[aln_idx:].index(vocab[delim_tok]) + aln_idx + 1
    mask[aln_idx:eos_idx] = [1] * (eos_idx - aln_idx)
    return mask

def process_aln(align_data, vocab, opts):
    # dataset generating options
    is_fixlen = "v" not in opts # fixed length
    is_joint = "j" in opts      # joint generation
    pad_between = "b" in opts   # pad between special tokens, not at the end.

    # tokenize and encode sequences
    if pad_between:
        max_seq_len = (
            max(max(len(data["seq1"]), len(data["seq2"])) for data in align_data)
            if not is_fixlen else len(align_data[0]["seq1"])
        )
        max_aln_len = max([len(data["aln1"]) for data in align_data])
        encodings = [
            encode_aln_pad_between(data, vocab, max_seq_len, max_aln_len, is_joint)
            for data in tqdm(align_data, desc="encode alignments")
        ]
        max_len = max([len(enc) for enc in encodings])
    else:
        encodings = [encode_aln(data, vocab, is_joint) for data in tqdm(align_data, desc="encode alignments")]
    
        # pad with [PAD] tokens
        max_len = max([len(enc) for enc in encodings])
        encodings = pad_encodings(encodings, max_len, vocab["[PAD]"])

    # get masks for target labels
    tgt_masks = [get_loss_mask(ids, vocab) for ids in encodings]

    return encodings, tgt_masks

def extract_alignment(prompt, vocab):
    """
    Extracts aln1 and aln2 from the input sequence based on special tokens.
    Args:
        prompt: a list of token IDs representing a sequence in the form of:
            [BOS] seq1 [SEP] seq2 [ALN] aln1 [SEP] aln2 [EOS]
        vocab: a dictionary mapping token IDs to actual tokens
    Returns: 
        (aln1, aln2), where aln1 and aln2 are lists of tokens
    """
    try:
        # Extract the [ALN] and [SEP] pos to distinguish aligned outputs
        aln_start = (prompt == vocab['[ALN]']).nonzero()[0].item() + 1
        sep_pos = (prompt[aln_start:] == vocab['[SEP]']).nonzero()

        if sep_pos.shape[0] == 0:
            return (None, None)
        elif sep_pos.shape[0] > 1 and sep_pos[0] == 0:
            sep_pos = aln_start + sep_pos[1].item()
        else:
            sep_pos = aln_start + sep_pos[0].item()

        aln_end = (prompt == vocab['[EOS]']).nonzero()
        aln_end = len(prompt) if aln_end.shape[0] == 0 else aln_end[0].item()

        # Extract alignments and remove [PAD] tokens
        aln1 = prompt[aln_start:sep_pos]
        aln2 = prompt[sep_pos+1:aln_end]
        aln1 = aln1[aln1 != vocab['[PAD]']]
        aln2 = aln2[aln2 != vocab['[PAD]']]

        return aln1, aln2

    except:
        return (None, None)

def extract_decoded_seq_aln(prompt):
    """
    Extract sequence1, sequence2, alignment1, and alignment2 from the given prompt.

    Args:
        prompt (str): The input string containing the sequences and alignments wrapped in [BOS]...[EOS].

    Returns:
        tuple: (sequence1, sequence2, alignment1, alignment2) if valid, otherwise None.
    """
    # Extract the portion of the string between [BOS] and [EOS]
    start = prompt.index("[BOS]") + len("[BOS]")
    seq_end = prompt.index("[ALN]")
    seqs = prompt[start:seq_end]

    # Split the content into its respective parts using [SEP]
    seqs = seqs.split("[SEP]")

    try:
        aln_start = prompt.index("[ALN]") + len("[ALN]")
        end = prompt.index("[EOS]") if "[EOS]" in prompt else len(prompt)
        alns = prompt[aln_start:end]

        sep_idx = [m.start() for m in re.finditer(r'\[SEP\]', alns)]
        if len(sep_idx) == 1:
            alns = alns.split("[SEP]")
        # HACK: for now, just return all the generated tokens as [a1, a2] when the model failed to align
        else:
            alns = [alns, alns]
        # if "[SEP]" in alns:
        #     sep_idx = alns.index("[SEP]")
        #     alns = [alns[:sep_idx], alns[sep_idx+len("[BOS]"):]]
        # if model fails to generate "[SEP]" just return generated part as a1 & a2

        return seqs[0], seqs[1], alns[0], alns[1]

    except (ValueError, IndexError) as e:
        print(f"Error extracting sequences and alignments: {e}")
        return (None, None, None, None)

def sample_train_balanced(data, config, seed=None):
    """
    - data['train']: list of dicts each with 'seq1','seq2'
    - config.num_sample: total desired samples (N)
    """
    import Levenshtein

    train = data['train']
    N = config.num_sample

    # 1) Compute ed & gap_count, build buckets & histograms
    data_ed    = defaultdict(list)
    hist_ed    = defaultdict(int)
    data_gaps  = defaultdict(list)
    hist_gaps  = defaultdict(int)

    for item in train:
        s1, s2 = item['seq1'], item['seq2']

        # edit distance
        ed = Levenshtein.distance(s1, s2)
        item['ed'] = ed
        hist_ed[ed] += 1
        data_ed[ed].append(item)

        # gap count
        g1 = item['aln1'].count('-')
        g2 = item['aln2'].count('-')
        assert g1 == g2, f"Unequal gaps: {g1} vs {g2}"
        gap_count = g1
        item['gap_count'] = gap_count
        hist_gaps[gap_count] += 1
        data_gaps[gap_count].append(item)

    # 2) Print availability
    print("Total sequences per edit distance:")
    for ed in sorted(hist_ed):
        print(f"  ed={ed}: {hist_ed[ed]}")
    print("Total sequences per gap count:")
    for g in sorted(hist_gaps):
        print(f"  gaps={g}: {hist_gaps[g]}")

    # 3) Determine quotas
    sorted_eds = sorted(hist_ed, key=lambda e: hist_ed[e])
    ed_small1, ed_small2 = sorted_eds[:2]           # two distances with fewest samples
    quota_ed1 = int(0.05 * N)
    quota_ed2 = int(0.10 * N)

    max_gaps  = max(hist_gaps)                      # the single largest gap count
    quota_gap = int(0.05 * N)

    sampled = []
    chosen_ids  = set()

    # 4) Sample smallest ED
    pool1 = data_ed[ed_small1]
    k1    = min(len(pool1), quota_ed1)
    sel1  = list(np.random.choice(pool1, size=k1, replace=False))
    sampled.extend(sel1)
    chosen_ids |= {id(x) for x in sel1}
    print(f"ED={ed_small1}   #selected: {k1}/{quota_ed1}")

    # 5) Sample 2nd-smallest ED
    pool2 = [x for x in data_ed[ed_small2] if id(x) not in chosen_ids]
    k2    = min(len(pool2), quota_ed2)
    sel2  = list(np.random.choice(pool2, size=k2, replace=False))
    sampled.extend(sel2)
    chosen_ids |= {id(x) for x in sel2}
    print(f"ED={ed_small2}   #selected: {k2}/{quota_ed2}")

    # 6) Sample largest-gap bucket
    poolg = [x for x in data_gaps[max_gaps] if id(x) not in chosen_ids]
    kg    = min(len(poolg), quota_gap)
    selg  = list(np.random.choice(poolg, size=kg, replace=False))
    sampled.extend(selg)
    chosen_ids |= {id(x) for x in selg}
    print(f"Gaps={max_gaps} #selected: {kg}/{quota_gap}")

    # 7) Fill the remainder uniformly
    remaining = N - len(sampled)
    if remaining > 0:
        rest_pool = [x for x in train if id(x) not in chosen_ids]
        selr      = list(np.random.choice(rest_pool, size=remaining, replace=False))
        sampled.extend(selr)
        print(f"Rest         #selected: {len(selr)}")
    else:
        print("No remaining slots to fill.")

    # 8) Final check & shuffle
    total = len(sampled)
    print(f"Total sampled = {total} (requested {N})")
    shuffle(sampled)

    return sampled