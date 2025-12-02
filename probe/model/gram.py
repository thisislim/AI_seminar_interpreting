import torch.nn as nn
import torch.nn.functional as F


class GramProbe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def _forward_impl(self, x):
        pass

    def forward(self, x):
        bsz = x.shape[0]
        if not "ful" in self.config.task:
            x = x[:, :self.crop_size, :self.crop_size]
        x = x.reshape(bsz, -1)

        x = self._forward_impl(x)

        return x.reshape(bsz, *self.out_size)

    def get_num_params(self):
        """Return the number of parameters in the model."""
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    @staticmethod
    def instantiate(config):
        parse = config.task[:3]
        model_map = {
            "gmr": Gram2MatRes, # resnet probe, hidden state
            # "rea": MatResProbe, # resnet probe, attention
            "gmf": Gram2MatMLP # Linear, hidden state X@X.T -> align matrix
        }
        if parse not in model_map:
            raise ValueError(f"Unknown model type '{config.task}'. Available types: {list(model_map.keys())}")
        return model_map[parse](config)


class Gram2MatMLP(GramProbe):
    def __init__(self, config):
        super().__init__(config)

        # for seq len l, 2l+3. [BOS], *s1, [SEP], *s2, [ALN]
        self.crop_size = config.block_size if "ful" in config.task else 2*config.dim_out + 1 + config.roi_extend
        self.out_size = [config.dim_out, config.dim_out] # set out_size to fit alignment matrix shape
        mat_shape = config.dim_out**2

        self.net = nn.ModuleList([
                nn.Linear(self.crop_size**2, config.n_embed),
                nn.ReLU(),
                nn.Linear(config.n_embed, mat_shape)
        ])

        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))
    
    def _forward_impl(self, x):
        for mod in self.net:
            x = mod(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super(ResidualBlock, self).__init__()
        self.left = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(inplace=True),
            nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(outchannel)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outchannel)
            )

    def forward(self, x):
        out = self.left(x)
        out = out + self.shortcut(x)
        out = F.relu(out)

        return out


class Gram2MatRes(nn.Module):
    """ResNet model for alignment matrix"""
    def __init__(self, config):
        super(Gram2MatRes, self).__init__()
        self.config = config
        self.out_size = [config.dim_out, config.dim_out]

        self.inplanes = 64
        self.conv1 = nn.Sequential(
            nn.Conv2d(config.n_head, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.layer1 = self._make_layer(ResidualBlock, 64, 2, stride=1)
        # self.layer2 = self._make_layer(ResidualBlock, 128, 2, stride=1)
        # self.layer3 = self._make_layer(ResidualBlock, 256, 2, stride=1)
        # self.layer4 = self._make_layer(ResidualBlock, 512, 2, stride=1)
        outplanes = self.inplanes
        outplanes *= (config.block_size//2)**2 if "ful" in config.task else (config.dim_out)**2
        self.fc = nn.Linear(outplanes, config.dim_out**2)

    def _make_layer(self, block, channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.inplanes, channels, stride))
            self.inplanes = channels
        return nn.Sequential(*layers)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if not "ful" in self.config.task:
            x = x[:, :, :2*self.config.dim_out, :2*self.config.dim_out]
        out = self.conv1(x) # (B, C, H, W)
        out = self.layer1(out)
        # out = self.layer2(out)
        # out = self.layer3(out)
        # out = self.layer4(out)
        out = F.avg_pool2d(out, 2)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out.reshape(x.shape[0], *self.out_size)

from dataclasses import dataclass

@dataclass
class ProbeConfig:
    task: str
    block_size: int
    n_embed: int
    dim_out: int
    layers: int = 1
    n_head: int = 1
    activation: bool = False
    vocab_size: int = None
    bias: bool = False


if __name__ == "__main__":
    import torch
    device = "cuda"
    x = torch.randn(3, 40, 40).to(device)
    conf = ProbeConfig(
        "gmhqtr", 40, 256, 11
    )
    model = GramProbe.instantiate(conf).to(device)
    print(model(x).shape)