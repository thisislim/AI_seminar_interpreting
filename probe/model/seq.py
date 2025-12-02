import torch.nn as nn
import torch.nn.functional as F


class SeqProbe(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.crop_size = config.block_size
        self.out_size = None

    def _forward_impl(self, x):
        pass

    def forward(self, x):
        bsz = x.shape[0]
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
        parser = config.task[:3]
        model_map = {
            # "tok": Hidden2SeqMLP, # fully connected probe, aligned sequence a1
            "pmt": Hidden2SeqMLP # fully connected probe, aligned sequence a1&a2
        }
        if parser not in model_map:
            raise ValueError(f"Unknown model type '{config.task}'. Available types: {list(model_map.keys())}")
        return model_map[parser](config)


class Hidden2SeqMLP(SeqProbe):
    """Probe model for aligned sequence"""
    def __init__(self, config):
        super().__init__(config)
        self.crop_size += config.roi_extend

        self.out_size = [config.dim_out, config.vocab_size]
        self.tgt_seq_len = config.dim_out  # Ensure output matches `a1` target length

        if config.layers == 1:
            mod_list = [nn.Linear(self.crop_size*config.n_embed, self.tgt_seq_len*config.vocab_size)]
        # TODO pick internal dim when layers > 2 comment out for now
        else:
            mod_list = [nn.Linear(self.crop_size*config.n_embed, self.crop_size)]
            for _ in range(0, config.layers-2):
                if config.activation:
                    mod_list.append(nn.ReLU())
                mod_list.append(nn.Linear(self.crop_size, self.crop_size))
            mod_list.append(nn.Linear(self.crop_size, self.tgt_seq_len*config.vocab_size))
            
        self.net = nn.ModuleList(mod_list)

        # report number of parameters
        print("number of parameters: %.2fk" % (self.get_num_params()/1e3,))
    
    def _forward_impl(self, x):
        bsz = x.shape[0]
        x = x[:, :self.crop_size, :]
        x = x.reshape(bsz, -1)
        for mod in self.net:
            x = mod(x)
        return x
