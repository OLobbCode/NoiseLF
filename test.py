import os
import torch

import Model
import Collector
from model import Clstm
from config import cfg
from dataset_loader import get_loader
from utils.Utils import device, imsave, load_snapshot, sigmoid, split_slices


def predict(model, x, fo):
    model_rgb, model_focal, model_clstm, model_intergration = model
    outf, _, _, outr, _, _ = model_clstm(*model_rgb(x), *model_focal(fo))
    return sigmoid(model_intergration(outf, outr))


def main():
    model = [Model.RGBNet(cfg.SOLVER.NCLASS), Model.FocalNet(cfg.SOLVER.NCLASS),
             Clstm.Clstm(cfg.SOLVER.NCLASS), Collector.Intergration(cfg.SOLVER.NCLASS)]
    load_snapshot(cfg.SYSTEM.ITERATION, model)
    for net in model:
        net.to(device).eval()

    os.makedirs(cfg.MAP_ROOT, exist_ok=True)
    with torch.no_grad():
        for count, data in enumerate(get_loader(cfg, 'test'), 1):
            x = data['image'].to(device)
            fo = split_slices(data['focal'].to(device))
            img_name = data['img_name'][0]

            out = predict(model, x, fo)
            out = out + torch.flip(predict(model, torch.flip(x, [2]), torch.flip(fo, [2])), [2])
            out = out + torch.flip(predict(model, torch.flip(x, [3]), torch.flip(fo, [3])), [3])
            out = out + torch.rot90(predict(model, torch.rot90(x, 1, (2, 3)), torch.rot90(fo, 1, (2, 3))), 3, (2, 3))

            imsave(os.path.join(cfg.MAP_ROOT, img_name + '.png'), out[0][0] / 4)
            print('image', img_name, 'is already saved', count)


if __name__ == '__main__':
    main()
