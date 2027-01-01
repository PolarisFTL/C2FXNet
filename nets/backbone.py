"""YOLOv7-Tiny feature extractor with output strides 8, 16, and 32."""

import torch
import torch.nn as nn


def autopad(k, p=None):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=nn.LeakyReLU(0.1, inplace=True)):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        if act is True:
            act = nn.LeakyReLU(0.1, inplace=True)
        self.act = act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Multi_Concat_Block(nn.Module):
    def __init__(self, c1, c2, c3, n=4, e=1, ids=(0,)):
        super().__init__()
        c_ = int(c2 * e)

        self.ids = ids
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = nn.ModuleList([Conv(c_ if i == 0 else c2, c2, 3, 1) for i in range(n)])
        self.cv4 = Conv(c_ * 2 + c2 * (len(ids) - 2), c3, 1, 1)

    def forward(self, x):
        x_1 = self.cv1(x)
        x_2 = self.cv2(x)

        x_all = [x_1, x_2]
        for block in self.cv3:
            x_2 = block(x_2)
            x_all.append(x_2)

        out = self.cv4(torch.cat([x_all[idx] for idx in self.ids], 1))
        return out


class MP(nn.Module):
    def __init__(self, k=2):
        super().__init__()
        self.m = nn.MaxPool2d(kernel_size=k, stride=k)

    def forward(self, x):
        return self.m(x)


class Backbone(nn.Module):
    def __init__(self, transition_channels, block_channels, n, pretrained=False):
        super().__init__()
        ids = [-1, -2, -3, -4]
        t, b = transition_channels, block_channels

        self.stem = Conv(3, t * 2, 3, 2)

        self.dark2 = nn.Sequential(
            Conv(t * 2, t * 4, 3, 2),
            Multi_Concat_Block(t * 4, b * 2, t * 4, n=n, ids=ids),
        )
        self.dark3 = nn.Sequential(
            MP(),
            Multi_Concat_Block(t * 4, b * 4, t * 8, n=n, ids=ids),
        )
        self.dark4 = nn.Sequential(
            MP(),
            Multi_Concat_Block(t * 8, b * 8, t * 16, n=n, ids=ids),
        )
        self.dark5 = nn.Sequential(
            MP(),
            Multi_Concat_Block(t * 16, b * 16, t * 32, n=n, ids=ids),
        )

        if pretrained:
            raise ValueError(
                "Load the local Tiny backbone via model_factory.build_model(pretrained=True)"
            )

    def forward(self, x):
        x = self.stem(x)
        x = self.dark2(x)
        feat1 = self.dark3(x)
        feat2 = self.dark4(feat1)
        feat3 = self.dark5(feat2)
        return feat1, feat2, feat3
