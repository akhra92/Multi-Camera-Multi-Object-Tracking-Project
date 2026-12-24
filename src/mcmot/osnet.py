"""OSNet-AIN x1.0: a small network trained to tell people apart (person re-identification), inference only.

Trimmed from deep-person-reid (https://github.com/KaiyangZhou/deep-person-reid, torchreid/models/osnet_ain.py); layer
names are unchanged so the published weights load. Paper: Zhou et al., Learning Generalisable Omni-Scale
Representations for Person Re-Identification, TPAMI 2021.

MIT License, Copyright (c) 2018 Kaiyang Zhou

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ConvNorm(nn.Module):
    """Convolution + batch (or instance) norm + optional ReLU."""

    def __init__(self, c_in, c_out, kernel, stride=1, padding=0, instance_norm=False, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=padding, bias=False)
        self.bn = nn.InstanceNorm2d(c_out, affine=True) if instance_norm else nn.BatchNorm2d(c_out)
        self.relu = relu

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.relu(x) if self.relu else x


class LightConv3x3(nn.Module):
    """1x1 convolution + depthwise 3x3 convolution."""

    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 1, bias=False)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False, groups=c)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(self.bn(self.conv2(self.conv1(x))))


class LightConvStream(nn.Module):
    def __init__(self, c, depth):
        super().__init__()
        self.layers = nn.Sequential(*[LightConv3x3(c) for _ in range(depth)])

    def forward(self, x):
        return self.layers(x)


class ChannelGate(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // reduction, 1)
        self.fc2 = nn.Conv2d(c // reduction, c, 1)

    def forward(self, x):
        g = F.adaptive_avg_pool2d(x, 1)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(g))))


class OSBlock(nn.Module):
    """Four parallel streams with growing receptive fields, fused by one shared gate."""

    def __init__(self, c_in, c_out, instance_norm=False):
        super().__init__()
        mid = c_out // 4
        self.conv1 = ConvNorm(c_in, mid, 1)
        self.conv2 = nn.ModuleList([LightConvStream(mid, depth) for depth in (1, 2, 3, 4)])
        self.gate = ChannelGate(mid)
        self.conv3 = ConvNorm(mid, c_out, 1, relu=False)
        self.IN = None
        if instance_norm:  # instance norm takes the place of the batch norm
            self.conv3.bn = nn.Identity()
            self.IN = nn.InstanceNorm2d(c_out, affine=True)
        self.downsample = ConvNorm(c_in, c_out, 1, relu=False) if c_in != c_out else None

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv3(sum(self.gate(stream(y)) for stream in self.conv2))
        if self.IN is not None:
            y = self.IN(y)
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


class OSNetAIN(nn.Module):
    """(N, 3, 256, 128) ImageNet-normalised RGB crops -> (N, 512) embeddings."""

    def __init__(self):
        super().__init__()
        self.conv1 = ConvNorm(3, 64, 7, stride=2, padding=3, instance_norm=True)
        self.conv2 = nn.Sequential(OSBlock(64, 256, True), OSBlock(256, 256, True))
        self.pool2 = nn.Sequential(ConvNorm(256, 256, 1), nn.AvgPool2d(2))
        self.conv3 = nn.Sequential(OSBlock(256, 384), OSBlock(384, 384, True))
        self.pool3 = nn.Sequential(ConvNorm(384, 384, 1), nn.AvgPool2d(2))
        self.conv4 = nn.Sequential(OSBlock(384, 512, True), OSBlock(512, 512))
        self.conv5 = ConvNorm(512, 512, 1)
        self.fc = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU())

    def forward(self, x):
        x = F.max_pool2d(self.conv1(x), 3, stride=2, padding=1)
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.conv5(self.conv4(x))
        return self.fc(x.mean(dim=(2, 3)))
