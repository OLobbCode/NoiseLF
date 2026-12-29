import os
import torchvision
from torch import optim

import Model
import Collector
from model import Clstm
from config import cfg
from dataset_loader import get_loader
from trainer import train_round
from utils.basic import set_seeds, save_config
from utils.Utils import device


def main():
    cfg.freeze()
    set_seeds(cfg)
    save_config(cfg)
    os.makedirs(cfg.VISUAL_ROOT, exist_ok=True)

    model_rgb = Model.RGBNet(cfg.SOLVER.NCLASS)
    model_focal = Model.FocalNet(cfg.SOLVER.NCLASS)
    model_clstm = Clstm.Clstm(cfg.SOLVER.NCLASS)
    model_intergration = Collector.Intergration(cfg.SOLVER.NCLASS)

    vgg19_bn = torchvision.models.vgg19_bn(weights=torchvision.models.VGG19_BN_Weights.DEFAULT)
    model_rgb.copy_params_from_vgg19_bn(vgg19_bn)
    model_focal.copy_params_from_vgg19_bn(vgg19_bn)

    model = [model_rgb, model_focal, model_clstm, model_intergration]
    for net in model:
        net.to(device)

    train_loader = get_loader(cfg, 'train')
    history = {}
    Disc_Thr = cfg.SOLVER.DISC
    for i, lr in enumerate(cfg.SOLVER.LR):
        optimizers = [optim.Adam(net.parameters(), lr=lr, weight_decay=cfg.SOLVER.WEIGHT_DECAY,
                                 betas=cfg.SOLVER.BETAS) for net in model]
        train_round(cfg, i, train_loader, history, optimizers, model, Disc_Thr)
        Disc_Thr = 0.5


if __name__ == '__main__':
    main()
