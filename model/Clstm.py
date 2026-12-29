import torch
import torch.nn as nn
import torch.nn.functional as F
from config import cfg


class Clstm(nn.Module):
    def __init__(self, n_class=2):
        super(Clstm, self).__init__()

        self.conv_cell2 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)
        self.conv_cell3 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)
        self.conv_cell4 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)
        self.conv_cell5 = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)

        self.conv_cell = nn.Conv2d(64 + 64, 4 * 64, 5, padding=2)

        self.conv_w2 = nn.Conv2d(64 * 13, 13, 1)
        self.conv_w3 = nn.Conv2d(64 * 13, 13, 1)
        self.conv_w4 = nn.Conv2d(64 * 13, 13, 1)
        self.conv_w5 = nn.Conv2d(64 * 13, 13, 1)

        self.pixel_score = nn.ModuleList(nn.Conv2d(64, 1, 1) for _ in range(4))

        for m in (2, 3, 4, 5):
            for k in (1, 3, 5, 7):
                setattr(self, 'Atrous_c%d_%d' % (k, m), nn.Conv2d(64, 64, 3, padding=k, dilation=k))
                setattr(self, 'Atrous_b%d_%d' % (k, m), nn.BatchNorm2d(64))
                setattr(self, 'Atrous_r%d_%d' % (k, m), nn.ReLU(inplace=True))
            setattr(self, 'Aconv_%d' % m, nn.Conv2d(64 * 5, 64, 1))

        for m in (1, 2, 3, 4, 5):
            setattr(self, 'conv_fcn2_%d' % m, nn.Conv2d(64, 64, 1))
            setattr(self, 'conv_h_%d' % m, nn.Conv2d(64, 64, 1))
            setattr(self, 'pool_avg_%d' % m, nn.AvgPool2d(64, stride=2, ceil_mode=True))
            setattr(self, 'conv_c_%d' % m, nn.Conv2d(64, 64, 1))

        self.prediction_focal = nn.Conv2d(64, 2, 1)
        self.dfeature_map = nn.Conv2d(64, 1, 1)
        self.dfeature_high_map = nn.Conv2d(64, 1, 1)
        self.prediction_rgb = nn.Conv2d(64, 2, 1)
        self.tfeature_map = nn.Conv2d(64, 1, 1)
        self.tfeature_high_map = nn.Conv2d(64, 1, 1)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        for cell in (self.conv_cell, self.conv_cell2, self.conv_cell3, self.conv_cell4, self.conv_cell5):
            nn.init.constant_(cell.bias[64:128], 1.0)

    def convlstm_cell(self, A, c):
        ai, af, ao, ag = torch.split(A, A.size(1) // 4, dim=1)
        i = torch.sigmoid(ai)
        f = torch.sigmoid(af)
        o = torch.sigmoid(ao)
        g = torch.tanh(ag)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return c, h

    @staticmethod
    def weight_slices(rgb, focal, score):
        views = torch.cat([rgb, *focal.chunk(12, dim=0)], dim=1)
        weights = score(F.adaptive_avg_pool2d(views, 1)).softmax(dim=1)
        return focal * weights[:, 1:].transpose(0, 1) * weights.shape[1]

    @staticmethod
    def update_rgb(rgb, refined, score):
        logits = score(F.instance_norm(refined))
        attention = logits.flatten(2).softmax(dim=2).view_as(logits)
        return rgb + rgb * attention * logits[0, 0].numel()

    def refine_slices(self, focal, conv):
        slices = torch.chunk(focal, 12, dim=0)
        c = h = slices[0]
        for x in slices:
            A = conv(torch.cat((x, h), dim=1))
            c, h = self.convlstm_cell(A, c)
        return h

    def multi_scale(self, x, m):
        outs = [x]
        for k in (1, 3, 5, 7):
            conv = getattr(self, 'Atrous_c%d_%d' % (k, m))
            bn = getattr(self, 'Atrous_b%d_%d' % (k, m))
            relu = getattr(self, 'Atrous_r%d_%d' % (k, m))
            outs.append(relu(bn(conv(x))))
        return getattr(self, 'Aconv_%d' % m)(torch.cat(outs, dim=1))

    def fuse_levels(self, x2, x3, x4, x5):
        h = x5
        c = torch.zeros_like(h)
        inputs = {5: x5, 4: x4 + x5, 3: x4 + x5 + x3, 2: x2 + x4 + x5 + x3}
        for m, x in inputs.items():
            w = getattr(self, 'conv_fcn2_%d' % m)(x) + getattr(self, 'conv_h_%d' % m)(h)
            w = getattr(self, 'conv_c_%d' % m)(getattr(self, 'pool_avg_%d' % m)(w))
            w = F.softmax(w, dim=1) * 64
            A = self.conv_cell(torch.cat((w * x, h), dim=1))
            c, h = self.convlstm_cell(A, c)
        return h

    @staticmethod
    def upsample(x):
        return F.interpolate(x, scale_factor=4, mode='bilinear', align_corners=False)

    def forward(self, r1, r2, r3, r4, r5, f1, f2, f3, f4, f5):
        f2 = self.refine_slices(self.weight_slices(r2, f2, self.conv_w2), self.conv_cell2)
        f3 = self.refine_slices(self.weight_slices(r3, f3, self.conv_w3), self.conv_cell3)
        f4 = self.refine_slices(self.weight_slices(r4, f4, self.conv_w4), self.conv_cell4)
        f5 = self.refine_slices(self.weight_slices(r5, f5, self.conv_w5), self.conv_cell5)
        high_depth = f5

        if cfg.SOLVER.FOCAL_ATT:
            r2 = self.update_rgb(r2, f2, self.pixel_score[0])
            r3 = self.update_rgb(r3, f3, self.pixel_score[1])
            r4 = self.update_rgb(r4, f4, self.pixel_score[2])
            r5 = self.update_rgb(r5, f5, self.pixel_score[3])

        r2 = self.multi_scale(r2, 2)
        r3 = self.multi_scale(r3, 3)
        r4 = self.multi_scale(r4, 4)
        r5 = self.multi_scale(r5, 5)
        high_texture = r5

        f2 = f2 + f2 * r2
        f3 = f3 + f3 * r3
        f4 = f4 + f4 * r4
        f5 = f5 + f5 * r5

        out_f = self.fuse_levels(f2, f3, f4, f5)
        out_r = self.fuse_levels(r2, r3, r4, r5)

        pred_focal = self.upsample(self.prediction_focal(out_f))
        pred_depth = self.upsample(self.dfeature_map(out_f))
        pred_depth_high = self.upsample(self.dfeature_high_map(high_depth))

        pred_rgb = self.upsample(self.prediction_rgb(out_r))
        pred_texture = self.upsample(self.tfeature_map(out_r))
        pred_texture_high = self.upsample(self.tfeature_high_map(high_texture))

        return pred_focal, pred_depth_high, pred_depth, pred_rgb, pred_texture_high, pred_texture
