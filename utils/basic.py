import os
import numpy as np
import torch


def set_seeds(cfg):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(cfg.SYSTEM.SEED)
    np.random.seed(cfg.SYSTEM.SEED)


def save_config(cfg):
    save_dir = os.path.join(cfg.SAVE_ROOT, cfg.SYSTEM.EXP_NAME)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'config.txt'), 'w') as f:
        f.write(str(cfg))
