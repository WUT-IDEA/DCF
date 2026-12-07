#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import json
import random
from itertools import product

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_dataset_conf(conf_root, dataset_name):
    if "_" in dataset_name:
        conf = conf_root[dataset_name.split("_")[0]]
    else:
        conf = conf_root[dataset_name]
    return conf


def iter_hyperparam_grid(conf):
    for lr, l2_reg, item_level_ratio, bundle_level_ratio, bundle_agg_ratio, embedding_size, num_layers, c_lambda, c_temp in \
            product(
                conf["lrs"],
                conf["l2_regs"],
                conf["item_level_ratios"],
                conf["bundle_level_ratios"],
                conf["bundle_agg_ratios"],
                conf["embedding_sizes"],
                conf["num_layerss"],
                conf["c_lambdas"],
                conf["c_temps"],
            ):
        yield lr, l2_reg, item_level_ratio, bundle_level_ratio, bundle_agg_ratio, embedding_size, num_layers, c_lambda, c_temp


def build_run_id(conf, lr, l2_reg, item_level_ratio, bundle_level_ratio, bundle_agg_ratio, embedding_size, num_layers, c_lambda, c_temp):
    settings = []
    if conf.get("info", "") != "":
        settings.append(conf["info"])
    settings.append(conf["aug_type"])
    if conf["aug_type"] == "ED":
        settings.append(str(conf["ed_interval"]))
    if conf["aug_type"] == "OP":
        assert item_level_ratio == 0 and bundle_level_ratio == 0 and bundle_agg_ratio == 0
    settings += [
        "Neg_%d" % conf["neg_num"],
        str(conf["batch_size_train"]),
        str(lr),
        str(l2_reg),
        str(embedding_size),
        str(item_level_ratio),
        str(bundle_level_ratio),
        str(bundle_agg_ratio),
        str(num_layers),
        str(c_lambda),
        str(c_temp),
    ]
    return "_".join(settings)


def apply_hyperparams(conf, lr, l2_reg, item_level_ratio, bundle_level_ratio, bundle_agg_ratio, embedding_size, num_layers, c_lambda, c_temp):
    conf["l2_reg"] = l2_reg
    conf["embedding_size"] = embedding_size
    conf["item_level_ratio"] = item_level_ratio
    conf["bundle_level_ratio"] = bundle_level_ratio
    conf["bundle_agg_ratio"] = bundle_agg_ratio
    conf["num_layers"] = num_layers
    conf["c_lambda"] = c_lambda
    conf["c_temp"] = c_temp


def rec_run_dir(dataset, run_id, model_type):
    """Fixed recommendation checkpoint root (shared across seeds)."""
    return "./checkpoints/%s/%s/%s" % (dataset, model_type, run_id)


def run_dir(dataset, run_id, model_type, seed=42):
    """Seed-scoped root for gen/distill stages."""
    return "./checkpoints/%s/%s/%s/%s" % (dataset, model_type, int(seed), run_id)


def rec_model_path(run_root):
    return os.path.join(run_root, "rec", "model.pt")


def rec_conf_path(run_root):
    return os.path.join(run_root, "rec", "conf.json")


def gen_model_path(run_root, target):
    return os.path.join(run_root, "gen", "%s.pt" % target)


def gen_conf_path(run_root, target):
    return os.path.join(run_root, "gen", "%s.json" % target)


def distill_model_path(run_root):
    return os.path.join(run_root, "distill", "model.pt")


def distill_conf_path(run_root):
    return os.path.join(run_root, "distill", "conf.json")


def log_dir(dataset, run_id, model_type, seed=None):
    if seed is None:
        return "./log/%s/%s/%s" % (dataset, model_type, run_id)
    return "./log/%s/%s/%s/%s" % (dataset, model_type, int(seed), run_id)


def log_file_path(dataset, run_id, name, model_type, seed=None):
    return os.path.join(log_dir(dataset, run_id, model_type, seed), name)


def runs_dir(dataset, run_id, model_type, seed=None):
    if seed is None:
        return "./runs/%s/%s/%s" % (dataset, model_type, run_id)
    return "./runs/%s/%s/%s/%s" % (dataset, model_type, int(seed), run_id)


def ensure_run_dirs(run_root, log_path, run_path, stages=("gen", "distill")):
    if os.path.isfile(log_path):
        os.rename(log_path, log_path + ".legacy")
    paths = [run_path, log_path]
    for stage in stages:
        if stage == "rec":
            paths.append(os.path.dirname(rec_model_path(run_root)))
        else:
            paths.append(os.path.join(run_root, stage))
    for path in paths:
        os.makedirs(path, exist_ok=True)


def save_json_conf(path, conf, extra=None):
    dump = dict(conf)
    dump.pop("device", None)
    if extra:
        dump.update(extra)
    json.dump(dump, open(path, "w"))
