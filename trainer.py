import os
import torch
import torch.nn.functional as F
from utils.Utils import *


def train_epoch(cfg, epoch, train_loader, history, optimizers, model, Disc_Thr):
    print('epoch {}'.format(epoch))
    model_rgb, model_focal, model_clstm, model_intergration = model
    for net in model:
        net.train()

    for batch_idx, data in enumerate(train_loader):
        x = data['image'].to(device)
        fo = data['focal'].to(device)
        img_name = data['img_name'][0]
        label = normalize_noise(data['noisy_label'].to(device))
        y_noise = label

        aug = None
        if cfg.SOLVER.AUG:
            aug = Augment(cfg.SOLVER.IMG_SIZE[0], cfg.SOLVER.CROP_MIN)
            x, fo, y_noise = aug(x), aug(fo), aug(label)

        f1, f2, f3, f4, f5 = model_focal(split_slices(fo))
        r1, r2, r3, r4, r5 = model_rgb(x)
        outf, _, dfeature_map, outr, _, lfeature_map = model_clstm(r1, r2, r3, r4, r5, f1, f2, f3, f4, f5)

        M1, M2 = update_history(history, img_name, outf, outr, label, cfg.SOLVER.DELTA, aug)
        if not cfg.SOLVER.FORGET:
            M1, M2 = torch.ones_like(M1), torch.ones_like(M2)
        out = sigmoid(model_intergration(M1 * outf, M2 * outr))

        loss = BCE(out, y_noise, ((M1 + M2) / 2).expand_as(out))
        loss_all = loss
        if cfg.SOLVER.SIDE_LOSS:
            loss_side = BCE(sigmoid(outf), y_noise, M1.expand_as(out)) + BCE(sigmoid(outr), y_noise, M2.expand_as(out))
            loss_all = loss_all + cfg.SOLVER.SIDE_LOSS * loss_side
        if cfg.SOLVER.AUX_LOSS:
            d = (data['depth'].to(device) > 0.7).float()
            l = (data['lab'].to(device) > Disc_Thr).float()
            if aug is not None:
                d, l = aug(d), aug(l)
            loss_all = loss_all + 0.5 * F.smooth_l1_loss(dfeature_map, d, reduction='sum') \
                                + 0.5 * F.smooth_l1_loss(lfeature_map, l, reduction='sum')

        for optimizer in optimizers:
            optimizer.zero_grad()
        loss_all.backward()
        total = loss_all.item()

        if cfg.SOLVER.ALPHA:
            scenes = sample_scenes(train_loader.dataset, data['idx'].item())
            for scene, other in zip(scenes, scenes[1:] + scenes[:1]):
                pred = correlation_samples(scene, model, history)
                target = normalize_noise(other['noisy_label'].unsqueeze(0).to(device))
                penalty = -cfg.SOLVER.ALPHA / len(scenes) * BCE(pred, target)
                penalty.backward()
                total += penalty.item()

        for optimizer in optimizers:
            optimizer.step()

        if batch_idx % cfg.SYSTEM.LOG_FREQ == 0:
            print('train loss: %.3f loss_crossentropy: %.3f epoch: %d num: %d' % (total, loss.item(), epoch, batch_idx))
            imsave(os.path.join(cfg.VISUAL_ROOT, img_name + '.png'), out[0][0])


def train_round(cfg, iteration, train_loader, history, optimizers, model, Disc_Thr):
    for epoch in range(1, cfg.SOLVER.EPOCHS + 1):
        epoch_cur = epoch + iteration * cfg.SOLVER.EPOCHS
        adjust_learning_rate(cfg, iteration, optimizers, epoch)
        train_epoch(cfg, epoch_cur, train_loader, history, optimizers, model, Disc_Thr)
        if epoch % cfg.SYSTEM.CHKPT_FREQ == 0:
            Check_point(epoch_cur, model)
