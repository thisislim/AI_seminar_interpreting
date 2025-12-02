import torch.nn as nn
import torch.nn.functional as F


class HiddenProbe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.crop_size = config.block_size if "ful" in config.task else config.block_size + config.roi_extend
        # self.dim_in = config.block_size * config.n_embed
        self.out_size = None

    def _forward_impl(self, x):
        pass

    def forward(self, x):
        bsz = x.shape[0]
        if not "ful" in self.config.task:
            x = x[:, :self.crop_size, :]
        x = self._forward_impl(x)

        return x.reshape(bsz, *self.out_size)

    def get_num_params(self):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    @staticmethod
    def instantiate(config):
        parse = config.task[:3]
        model_map = {
            "hsf": Hidden2ScrMLP, # fully connected probe, score
            "hmf": Hidden2MatMLP, # fully connected probe, matrix
            "hsa": Hidden2ScrAtl, # attention-like probe, score
            "hma": Hidden2MatAtl, # attention-like probe, matrix
            "hdf": Hidden2DashMLP, # MLP, dash binary
            "hda": Hidden2DashAtl, # attention-like probe, dash binary
            # "reh": MatResProbe, # resnet probe, hidden state
            # "rea": MatResProbe, # resnet probe, attention
        }
        if parse not in model_map:
            raise ValueError(f"Unknown model type '{config.task}'. Available types: {list(model_map.keys())}")
        return model_map[parse](config)


class Hidden2ScrMLP(HiddenProbe):
    """Probe model for alignment output score"""
    def __init__(self, config):
        super().__init__(config)

        self.out_size = [1]

        if config.layers == 1:
            mod_list = [nn.Linear(self.crop_size*config.n_embed, 1)]
        # TODO pick internal dim when layers > 2 comment out for now
        else:
            mod_list = [nn.Linear(self.crop_size*config.n_embed, config.block_size)]
            for _ in range(0, config.layers-2):
                if config.activation:
                    mod_list.append(nn.ReLU())
                mod_list.append(nn.Linear(config.block_size, config.block_size))
            mod_list.append(nn.Linear(config.block_size, 1))

        self.net = nn.ModuleList(mod_list)

        # report number of parameters
        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))
    
    def _forward_impl(self, x):
        bsz = x.shape[0]
        x = x.reshape(bsz, -1)
        for mod in self.net:
            x = mod(x)
        return x


class Hidden2MatMLP(HiddenProbe):
    """Probe model for alignment matrix"""
    def __init__(self, config):
        super().__init__(config)

        self.out_size = [config.dim_out, config.dim_out] # set out_size to fit alignment matrix shape
        mat_shape = config.dim_out**2

        mod_list = [nn.Linear(self.crop_size*config.n_embed, mat_shape)]
        for _ in range(0, config.layers-1):
            if config.activation:
                mod_list.append(nn.ReLU())
            mod_list.append(nn.Linear(mat_shape, mat_shape))

        self.net = nn.ModuleList(mod_list)

        # report number of parameters
        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))
    
    def _forward_impl(self, x):
        bsz = x.shape[0]
        x = x.reshape(bsz, -1)
        for mod in self.net:
            x = mod(x)
        return x


class Hidden2DashMLP(HiddenProbe):
    """Probe model for Dash probing"""
    def __init__(self, config):
        super().__init__(config)

        self.out_size = [config.dim_out] # set out_size to fit alignment matrix shape
        mat_shape = config.dim_out

        mod_list = [nn.Linear(self.crop_size*config.n_embed, mat_shape)]
        for _ in range(0, config.layers-1):
            if config.activation:
                mod_list.append(nn.ReLU())
            mod_list.append(nn.Linear(mat_shape, mat_shape))

        self.net = nn.ModuleList(mod_list)

        # report number of parameters
        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))

    def _forward_impl(self, x):
        bsz = x.shape[0]
        x = x.reshape(bsz, -1)
        for mod in self.net:
            x = mod(x)
        return x


class Hidden2ScrAtl(HiddenProbe):
    """Attention-like Probe model for alignment output score"""
    def __init__(self, config):
        super().__init__(config)

        self.out_size = [1]

        self.internal = nn.Linear(config.n_embed, config.n_embed, bias=config.bias)
        self.head = nn.Linear(self.crop_size**2, 1)

        # report number of parameters
        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))

    def _forward_impl(self, x):
        bsz = x.shape[0]
        inner = self.internal(x)
        x = inner @ x.permute(0, 2, 1)
        x = x.reshape(bsz, -1)
        x = self.head(x)
        return x


class Hidden2MatAtl(HiddenProbe):
    """Attention-like Probe model for alignment matrix"""
    def __init__(self, config):
        super().__init__(config)

        self.out_size = [config.dim_out, config.dim_out]

        self.internal = nn.Linear(config.n_embed, config.n_embed, bias=config.bias)
        self.head = nn.Linear(self.crop_size**2, config.dim_out**2)

        # report number of parameters
        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))

    def _forward_impl(self, x):
        bsz = x.shape[0]
        inner = self.internal(x)
        x = inner @ x.permute(0, 2, 1)
        x = x.reshape(bsz, -1)
        x = self.head(x)
        return x


class Hidden2DashAtl(HiddenProbe):
    """Attention-like Probe model for alignment matrix"""
    def __init__(self, config):
        super().__init__(config)

        self.out_size = [config.dim_out]

        self.internal = nn.Linear(config.n_embed, config.n_embed, bias=config.bias)
        self.head = nn.Linear(self.crop_size**2, config.dim_out)

        # report number of parameters
        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))

    def _forward_impl(self, x):
        bsz = x.shape[0]
        inner = self.internal(x)
        x = inner @ x.permute(0, 2, 1)
        x = x.reshape(bsz, -1)
        x = self.head(x)
        return x


# class ResidualBlock(nn.Module):
#     def __init__(self, inchannel, outchannel, stride=1):
#         super(ResidualBlock, self).__init__()
#         self.left = nn.Sequential(
#             nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
#             nn.BatchNorm2d(outchannel),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.BatchNorm2d(outchannel)
#         )
#         self.shortcut = nn.Sequential()
#         if stride != 1 or inchannel != outchannel:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(outchannel)
#             )

#     def forward(self, x):
#         out = self.left(x)
#         out = out + self.shortcut(x)
#         out = F.relu(out)

#         return out


# class MatResProbe(nn.Module):
#     """ResNet model for alignment matrix"""
#     def __init__(self, config):
#         super(MatResProbe, self).__init__()
#         self.config = config
#         self.out_size = [config.dim_out, config.dim_out]

#         self.inplanes = 64
#         self.conv1 = nn.Sequential(
#             nn.Conv2d(config.n_head, 64, kernel_size=3, stride=1, padding=1, bias=False),
#             nn.BatchNorm2d(64),
#             nn.ReLU()
#         )
#         self.layer1 = self._make_layer(ResidualBlock, 64, 2, stride=1)
#         self.layer2 = self._make_layer(ResidualBlock, 128, 2, stride=1)
#         self.layer3 = self._make_layer(ResidualBlock, 256, 2, stride=1)
#         self.layer4 = self._make_layer(ResidualBlock, 512, 2, stride=1)
#         outplanes = self.inplanes
#         outplanes *= (config.block_size//2)**2 if "ful" in config.task else (config.dim_out)**2
#         self.fc = nn.Linear(outplanes, config.dim_out**2)

#     def _make_layer(self, block, channels, num_blocks, stride):
#         strides = [stride] + [1] * (num_blocks - 1)
#         layers = []
#         for stride in strides:
#             layers.append(block(self.inplanes, channels, stride))
#             self.inplanes = channels
#         return nn.Sequential(*layers)

#     def forward(self, x):
#         if x.dim() == 3:
#             x = x.unsqueeze(1)
#         if self.config.task[-3:] == "qtr":
#             x = x[:, :, :2*self.config.dim_out, :2*self.config.dim_out]
#         out = self.conv1(x) # (B, C, H, W)
#         out = self.layer1(out)
#         out = self.layer2(out)
#         out = self.layer3(out)
#         out = self.layer4(out)
#         out = F.avg_pool2d(out, 2)
#         out = out.view(out.size(0), -1)
#         out = self.fc(out)
#         return out.reshape(x.shape[0], *self.out_size)
