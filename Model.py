import torch.nn as nn
import torch.nn.functional as F


class VGGNet(nn.Module):
    def __init__(self, n_class=2):
        super(VGGNet, self).__init__()

        self.conv1_1 = nn.Conv2d(3, 64, 3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64)
        self.relu1_1 = nn.ReLU(inplace=True)
        self.conv1_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64)
        self.relu1_2 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.conv2_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128)
        self.relu2_1 = nn.ReLU(inplace=True)
        self.conv2_2 = nn.Conv2d(128, 128, 3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128)
        self.relu2_2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.conv3_1 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256)
        self.relu3_1 = nn.ReLU(inplace=True)
        self.conv3_2 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256)
        self.relu3_2 = nn.ReLU(inplace=True)
        self.conv3_3 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn3_3 = nn.BatchNorm2d(256)
        self.relu3_3 = nn.ReLU(inplace=True)
        self.conv3_4 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn3_4 = nn.BatchNorm2d(256)
        self.relu3_4 = nn.ReLU(inplace=True)
        self.pool3 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.conv4_1 = nn.Conv2d(256, 512, 3, padding=1)
        self.bn4_1 = nn.BatchNorm2d(512)
        self.relu4_1 = nn.ReLU(inplace=True)
        self.conv4_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn4_2 = nn.BatchNorm2d(512)
        self.relu4_2 = nn.ReLU(inplace=True)
        self.conv4_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn4_3 = nn.BatchNorm2d(512)
        self.relu4_3 = nn.ReLU(inplace=True)
        self.conv4_4 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn4_4 = nn.BatchNorm2d(512)
        self.relu4_4 = nn.ReLU(inplace=True)
        self.pool4 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.conv5_1 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_1 = nn.BatchNorm2d(512)
        self.relu5_1 = nn.ReLU(inplace=True)
        self.conv5_2 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_2 = nn.BatchNorm2d(512)
        self.relu5_2 = nn.ReLU(inplace=True)
        self.conv5_3 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_3 = nn.BatchNorm2d(512)
        self.relu5_3 = nn.ReLU(inplace=True)
        self.conv5_4 = nn.Conv2d(512, 512, 3, padding=1)
        self.bn5_4 = nn.BatchNorm2d(512)
        self.relu5_4 = nn.ReLU(inplace=True)

        self.conv5_c = nn.Conv2d(512, 64, 3, padding=1)

        self.conv4_c = nn.Conv2d(512, 64, 3, padding=1)

        self.conv3_c = nn.Conv2d(256, 64, 3, padding=1)

        self.conv2_c = nn.Conv2d(128, 64, 3, padding=1)

        self.down = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.relu1_1(self.bn1_1(self.conv1_1(x)))
        h = self.relu1_2(self.bn1_2(self.conv1_2(h)))
        pool1 = self.pool1(h)

        h = self.relu2_1(self.bn2_1(self.conv2_1(pool1)))
        h = self.relu2_2(self.bn2_2(self.conv2_2(h)))
        pool2 = self.pool2(h)

        h = self.relu3_1(self.bn3_1(self.conv3_1(pool2)))
        h = self.relu3_2(self.bn3_2(self.conv3_2(h)))
        h = self.relu3_3(self.bn3_3(self.conv3_3(h)))
        h = self.relu3_4(self.bn3_4(self.conv3_4(h)))
        pool3 = self.pool3(h)

        h = self.relu4_1(self.bn4_1(self.conv4_1(pool3)))
        h = self.relu4_2(self.bn4_2(self.conv4_2(h)))
        h = self.relu4_3(self.bn4_3(self.conv4_3(h)))
        h = self.relu4_4(self.bn4_4(self.conv4_4(h)))
        pool4 = self.pool4(h)

        h = self.relu5_1(self.bn5_1(self.conv5_1(pool4)))
        h = self.relu5_2(self.bn5_2(self.conv5_2(h)))
        h = self.relu5_3(self.bn5_3(self.conv5_3(h)))
        pool5 = self.relu5_4(self.bn5_4(self.conv5_4(h)))

        pool1 = self.down(pool1)
        pool2 = self.conv2_c(pool2) + pool1
        pool3 = self.upsample(self.conv3_c(pool3))
        pool4 = self.upsample(self.upsample(self.conv4_c(pool4)))
        pool5 = self.upsample(self.upsample(self.conv5_c(pool5)))
        pool5 = pool5 + pool4 + pool3

        return pool1, pool2, pool3, pool4, pool5

    @staticmethod
    def upsample(x):
        return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)

    def copy_params_from_vgg19_bn(self, vgg19_bn):
        src = [m for m in vgg19_bn.features if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
        dst = [m for m in self.children() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d))]
        for l1, l2 in zip(src, dst):
            l2.load_state_dict(l1.state_dict())


class RGBNet(VGGNet):
    pass


class FocalNet(VGGNet):
    pass
