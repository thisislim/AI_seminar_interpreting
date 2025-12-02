from dataclasses import dataclass

import torch.nn as nn
import torch.nn.functional as F

from probe.model.hidden import HiddenProbe
from probe.model.gram import GramProbe
from probe.model.seq import SeqProbe


@dataclass
class ProbeConfig:
    task: str
    block_size: int
    n_embed: int # GPT embedding dimension
    h_embed: int # hidden dimension in probe
    dim_out: int
    layers: int = 1
    n_head: int = 1
    activation: bool = False
    vocab_size: int = None
    bias: bool = False
    # number of extra tokens to include beyond the [ALN] token.
    roi_extend: int = 0 # Default 0 (no extension) and -1 excludes [ALN]


class PathProbe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = None

    def forward(self, x):
        if hasattr(self, "emb"):
            x = self.emb(x)
        out = self.model(x)
        out = F.sigmoid(out)
        return out

    def configure(self, input_type):
        # HACK: instantiate probe models and just store it in the self.model
        config = self.config
        if input_type == "hidden":
            assert config.task[:3] in ["hmf", "hma", "hdf", "hda"]
            self.model = HiddenProbe.instantiate(config)
        elif input_type == "gram":
            assert config.task[:3] in ["gmf", "gmr"]
            self.model = GramProbe.instantiate(config)
        elif input_type == "baseline":
            self.model = HiddenProbe.instantiate(config)
            self.emb = nn.Embedding(config.vocab_size, config.n_embed)
    
    @staticmethod
    def instantiate(config, input_type):
        model = PathProbe(config)
        model.configure(input_type)
        return model
