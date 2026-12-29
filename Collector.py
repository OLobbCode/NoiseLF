import torch
import torch.nn as nn


class Intergration(nn.Module):
    def __init__(self, n_class=2):
        super(Intergration, self).__init__()
        self.prediction = nn.Conv2d(4, 2, 1, padding=0)
        with torch.no_grad():
            self.prediction.weight.zero_()
            self.prediction.bias.zero_()
            for c in range(2):
                self.prediction.weight[c, [c, c + 2]] = 0.5

    def forward(self, x1, x2):
        assert x1.shape == x2.shape
        return self.prediction(torch.cat((x1, x2), dim=1))
