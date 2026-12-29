import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from config import cfg

device = cfg.SYSTEM.DEVICE if torch.cuda.is_available() else 'cpu'


def adjust_learning_rate(cfg, iteration, optimizers, epoch):
    lr = cfg.SOLVER.LR[iteration] * (1 - epoch / (cfg.SOLVER.EPOCHS + 1)) ** 0.95
    for optimizer in optimizers:
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
    return lr


def Check_point(epoch, models):
    for name, model in zip(['rgb', 'focal', 'clstm', 'intergration'], models):
        path = os.path.join(cfg.SAVE_ROOT, cfg.SYSTEM.EXP_NAME, '%s_snapshot_%d.pth' % (name, epoch))
        torch.save(model.state_dict(), path)
    print('save: snapshot_%d' % epoch)


def load_snapshot(epoch, models):
    for name, model in zip(['rgb', 'focal', 'clstm', 'intergration'], models):
        path = os.path.join(cfg.SAVE_ROOT, cfg.SYSTEM.EXP_NAME, '%s_snapshot_%d.pth' % (name, epoch))
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    print('load: snapshot_%d' % epoch)


def sigmoid(pred):
    return torch.sigmoid(pred)[:, 1:2]


def BCE(output, target, weight=None):
    return F.binary_cross_entropy(output, target, weight=weight, reduction='sum')


def normalize_noise(y):
    low, high = y.amin((2, 3), keepdim=True), y.amax((2, 3), keepdim=True)
    return torch.where(high > low, (y - low) / (high - low).clamp_min(1e-8), y / 10.0)


def update_acc(acc, out1, out2, y, delta):
    y = y.squeeze().cpu().numpy()
    for k, out in enumerate((out1, out2)):
        out = out.detach().squeeze().cpu().numpy()
        acc[2 * k] = acc[2 * k + 1]
        acc[2 * k + 1] = np.abs(y - out) <= delta


def update_forget(acc, forget, learnt, visits):
    visits += 1
    for k in range(2):
        last, cur = acc[2 * k], acc[2 * k + 1]
        learnt[k] |= cur
        forget[k][cur < last] += cfg.SOLVER.G_STEP
        if cfg.SOLVER.UNLEARNED and cur.mean() > 0.5:
            forget[k][(learnt[k] == 0) & (visits > cfg.SOLVER.UNLEARNED)] += cfg.SOLVER.G_STEP


def update_M(forget):
    M = 2 / (1 + np.exp(cfg.SOLVER.A * forget.astype(np.float32) ** 2))
    M = torch.from_numpy(M).float().to(device)
    return M[0], M[1]


def update_history(history, name, outf, outr, noisy, delta, aug=None):
    if name not in history:
        h, w = noisy.shape[-2:]
        history[name] = (np.zeros((4, h, w), np.uint8), np.zeros((2, h, w), np.uint16),
                         np.zeros((2, h, w), np.uint8), np.zeros((h, w), np.uint16))
    state = history[name]
    sf, sr = sigmoid(outf), sigmoid(outr)
    if aug is None:
        update_acc(state[0], sf, sr, noisy, delta)
        update_forget(*state)
        return update_M(state[1])

    region = [aug.region(x) for x in state]
    update_acc(region[0], aug.inverse(sf), aug.inverse(sr), aug.region(noisy), delta)
    update_forget(*region)
    M1, M2 = update_M(state[1])
    return aug(M1[None, None]), aug(M2[None, None])


class Augment:
    def __init__(self, size, crop_min):
        self.size = size
        self.side = np.random.randint(int(round(size * crop_min)), size + 1)
        self.top, self.left = np.random.randint(0, size - self.side + 1, 2)
        self.flip = np.random.rand() < 0.5
        self.turns = np.random.randint(4)

    def region(self, x):
        return x[..., self.top:self.top + self.side, self.left:self.left + self.side]

    def __call__(self, x):
        x = F.interpolate(self.region(x), size=(self.size, self.size), mode='bilinear', align_corners=False)
        if self.flip:
            x = torch.flip(x, [3])
        return torch.rot90(x, self.turns, dims=(2, 3))

    def inverse(self, x):
        x = torch.rot90(x, -self.turns, dims=(2, 3))
        if self.flip:
            x = torch.flip(x, [3])
        return F.interpolate(x, size=(self.side, self.side), mode='bilinear', align_corners=False)


def sample_scenes(dataset, current, num=3):
    index = np.random.choice(len(dataset) - 1, num, replace=False)
    index = index + (index >= current)
    return [dataset[i] for i in index.tolist()]


def correlation_samples(sample, model, history):
    model_rgb, model_focal, model_clstm, model_intergration = model
    x = sample['image'].unsqueeze(0).to(device)
    fo = split_slices(sample['focal'].unsqueeze(0).to(device))
    outf, _, _, outr, _, _ = model_clstm(*model_rgb(x), *model_focal(fo))
    if cfg.SOLVER.FORGET and sample['img_name'] in history:
        M1, M2 = update_M(history[sample['img_name']][1])
        outf, outr = outf * M1, outr * M2
    return sigmoid(model_intergration(outf, outr))


def split_slices(fo):
    return fo.reshape(12, 3, *fo.shape[-2:])


def imsave(file_name, img):
    plt.imsave(file_name, img.detach().cpu().numpy(), cmap='gray')
