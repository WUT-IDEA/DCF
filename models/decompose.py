#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch


def decompose_from_e(x, e, t):
    s = (x * e).sum(dim=1, keepdim=True)
    x_pop = s * e
    x_pref = x - t * x_pop
    return x_pop, x_pref


def e_pop_dir_fallback(x):
    mu = x.mean(dim=0, keepdim=True)
    return mu / mu.norm(p=2, dim=1, keepdim=True)
