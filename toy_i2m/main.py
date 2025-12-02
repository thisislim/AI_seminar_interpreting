import os
from torch.distributed import init_process_group, destroy_process_group

from configurator import resolve_config_from_cli
from toy_i2m.train import train
from toy_i2m.eval import eval


if __name__ == "__main__":
    config = resolve_config_from_cli()
    
    ddp = int(os.environ.get('RANK', -1)) != -1 # is this a ddp run?
    if ddp:
        init_process_group(backend=config.backend)

    train(config)

    # set required argument for evaluation manually
    config.init_from = "resume"
    config.max_new_tokens = None # this will be configured automatically in eval()
    config.eval_only = False
    if not hasattr(config, 'eval_dataset'):
        config.eval_dataset = None
    eval(config)

    if ddp:
        destroy_process_group()