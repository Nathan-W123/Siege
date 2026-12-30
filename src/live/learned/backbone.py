"""RegNetX-400MF in plain PyTorch, whole or cut short.

Module names match torchvision's, so its BSD-licensed ImageNet weights load as
a starting point for training. Nothing here imports torchvision, and live play
needs nothing the project does not already depend on.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from torch import nn

WIDTHS = (32, 64, 160, 400)
DEPTHS = (1, 2, 7, 12)
GROUP_WIDTH = 16

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def conv_bn(c_in, c_out, k, stride=1, groups=1, act=True) -> nn.Sequential:
    layers = [nn.Conv2d(c_in, c_out, k, stride, k // 2, groups=groups, bias=False),
              nn.BatchNorm2d(c_out)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Block(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.proj = (conv_bn(c_in, c_out, 1, stride, act=False)
                     if c_in != c_out or stride != 1 else None)
        self.f = nn.Sequential(OrderedDict(
            a=conv_bn(c_in, c_out, 1),
            b=conv_bn(c_out, c_out, 3, stride, groups=c_out // GROUP_WIDTH),
            c=conv_bn(c_out, c_out, 1, act=False)))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        short = x if self.proj is None else self.proj(x)
        return self.activation(short + self.f(x))


def stem() -> nn.Sequential:
    return conv_bn(3, 32, 3, 2)


def stages(count: int = 4) -> nn.Sequential:
    """The first `count` stages; stage n runs at 1 / 2**(n + 1) of the input."""
    out, c_in = OrderedDict(), 32
    for s, (c, depth) in enumerate(zip(WIDTHS[:count], DEPTHS), start=1):
        blocks = OrderedDict()
        for i in range(depth):
            blocks[f"block{s}-{i}"] = Block(c_in, c, 2 if i == 0 else 1)
            c_in = c
        out[f"block{s}"] = nn.Sequential(blocks)
    return nn.Sequential(out)


def normalise(images: np.ndarray) -> torch.Tensor:
    """uint8 NHWC pictures -> the normalised NCHW batch the backbone expects."""
    x = images.astype(np.float32) / 255.0
    x = (x - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def load_imagenet(net: nn.Module, path) -> None:
    """Start `net`'s stem and stages from torchvision's ImageNet weights."""
    have = net.state_dict()
    state = {k: v for k, v in torch.load(path, map_location="cpu", weights_only=True).items()
             if k in have and v.shape == have[k].shape}
    wanted = {k for k in have if k.startswith(("stem.", "trunk_output."))}
    missing = wanted - set(state)
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} backbone tensors, e.g. {sorted(missing)[0]}")
    net.load_state_dict({k: state[k] for k in wanted}, strict=False)
