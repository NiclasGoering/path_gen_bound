"""Inference-compatible CIFAR ResNet, matching figures/fig_rep/atlas.py.

Every ReLU input is explicit. No inplace mutation or torchvision dependency.
Checkpoint keys and native forward operations match the saved SmallResNet.
"""
from collections import OrderedDict
import torch
from torch import nn
from torch.nn import functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.skip = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.skip = nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride, bias=False), nn.BatchNorm2d(out_c))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        pre_act = self.bn2(self.conv2(out)) + self.skip(x)
        return F.relu(pre_act), pre_act


class SmallResNet(nn.Module):
    def __init__(self, k=64):
        super().__init__()
        self.k = k
        self.conv1 = nn.Conv2d(3, k, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(k)
        self.layer1 = nn.ModuleList([BasicBlock(k, k), BasicBlock(k, k)])
        self.layer2 = nn.ModuleList([BasicBlock(k, 2*k, 2), BasicBlock(2*k, 2*k)])
        self.layer3 = nn.ModuleList([BasicBlock(2*k, 4*k, 2), BasicBlock(4*k, 4*k)])
        self.layer4 = nn.ModuleList([BasicBlock(4*k, 8*k, 2), BasicBlock(8*k, 8*k)])
        self.fc = nn.Linear(8*k, 10)

    def forward(self, x, return_all=False):
        x = F.relu(self.bn1(self.conv1(x)))
        last_pre = None
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in stage:
                x, last_pre = block(x)
        features = F.adaptive_avg_pool2d(x, 1).flatten(1)
        logits = self.fc(features)
        return (logits, features, last_pre) if return_all else logits

    def forward_trace(self, x):
        """Return genuine preactivations at all 17 ReLU sites plus residual terms."""
        sites = OrderedDict()
        residuals = {}
        stem = self.bn1(self.conv1(x))
        sites['stem'] = stem
        x = F.relu(stem)
        for stage_index in range(1, 5):
            stage = getattr(self, f'layer{stage_index}')
            for block_index, block in enumerate(stage):
                name = f'layer{stage_index}.{block_index}'
                internal = block.bn1(block.conv1(x))
                sites[name + '.branch'] = internal
                branch = block.bn2(block.conv2(F.relu(internal)))
                identity = block.skip(x)
                post_add = branch + identity
                sites[name + '.out'] = post_add
                residuals[name + '.out'] = (branch, identity)
                x = F.relu(post_add)
        features = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(features), sites, residuals
