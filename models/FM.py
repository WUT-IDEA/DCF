#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp

def fm_timestep_embedding(t, dim, device):
    """t: [B] in [0, 1]. Sinusoidal embedding."""
    half = dim // 2
    t = t.float().view(-1, 1)
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros(t.shape[0], 1, device=device)], dim=-1)
    return emb


class ConstantOnes(nn.Module):
    def __init__(self, out_features):
        super().__init__()
        self.out_features = out_features

    def forward(self, x):
        return x.new_ones(x.size(0), self.out_features)


class FlowVelocity(nn.Module):
    """Velocity field v(x, t) for rectified flow."""

    def __init__(self, dim, time_dim, hidden_mult):
        super().__init__()
        self.dim = dim
        self.time_dim = time_dim
        h = int(max(dim * hidden_mult, dim))

        self.time_fc = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.net = nn.Sequential(
            nn.Linear(dim + time_dim, h * 2),
            nn.SiLU(),
            nn.Linear(h * 2, h * 2),
            nn.SiLU(),
            nn.Linear(h * 2, dim),
        )

    def forward(self, x, t):
        te = fm_timestep_embedding(t, self.time_dim, x.device)
        te = self.time_fc(te)
        return self.net(torch.cat([x, te], dim=-1))


class PopDirectionMLP(nn.Module):
    """Map flow-generated features to a pop-direction vector (before unit normalize)."""

    def __init__(self, dim, hidden_mult):
        super().__init__()
        h = int(max(dim * hidden_mult, dim))
        self.net = nn.Sequential(
            nn.Linear(dim, h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, dim),
            # nn.Linear(dim, dim),
        )

    def forward(self, x):
        return self.net(x)
