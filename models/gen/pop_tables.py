#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np
import torch


def build_fm_pop_tables(conf, adapter):
    """Build popularity tables from a DualViewRec adapter."""
    ub_graph = adapter.ub_graph
    bi_graph = adapter.bi_graph

    bundle_pop = np.asarray(ub_graph.sum(axis=0)).ravel().astype(np.float64)
    bundle_pop_cond = np.log1p(np.maximum(bundle_pop, 0.0))
    power_b = max(float(conf["fm_pop_log_power_bundle"]), 1e-8)
    bundle_pop_cond = np.power(bundle_pop_cond, power_b)
    bp_min, bp_max = float(bundle_pop_cond.min()), float(bundle_pop_cond.max())
    bundle_pop_norm = (bundle_pop_cond - bp_min) / (bp_max - bp_min + 1e-12)

    bundle_pop_raw = np.asarray(ub_graph.sum(axis=0)).ravel().astype(np.float64)
    item_pop = np.asarray(bi_graph.T @ bundle_pop_raw.reshape(-1, 1)).ravel().astype(np.float64)
    item_pop_cond = np.log1p(np.maximum(item_pop, 0.0))
    power_i = max(float(conf["fm_pop_log_power_item"]), 1e-8)
    item_pop_cond = np.power(item_pop_cond, power_i)
    ip_min, ip_max = float(item_pop_cond.min()), float(item_pop_cond.max())
    item_pop_norm = (item_pop_cond - ip_min) / (ip_max - ip_min + 1e-12)

    device = conf["device"]
    return {
        "bundle_pop_norm": torch.from_numpy(bundle_pop_norm.astype(np.float32)).to(device),
        "item_pop_norm": torch.from_numpy(item_pop_norm.astype(np.float32)).to(device),
    }
