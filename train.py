#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gc
import os
import yaml
import json
import argparse
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import torch
import torch.optim as optim

from utility import Datasets
from models.registry import get_model_view
from run_utils import (
    load_dataset_conf,
    iter_hyperparam_grid,
    build_run_id,
    apply_hyperparams,
    rec_run_dir,
    rec_model_path,
    rec_conf_path,
    log_dir,
    log_file_path,
    runs_dir,
    ensure_run_dirs,
)
from metrics import init_best_metrics, log_metrics, print_final_metrics, test_rec
import eval_model


def get_cmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", default="0", type=str)
    parser.add_argument("-d", "--dataset", default="Youshu", type=str)
    parser.add_argument("-m", "--model", default="CrossCBR", type=str)
    parser.add_argument("-i", "--info", default="", type=str)
    parser.add_argument("--resume", action="store_true", help="skip training if checkpoint exists")
    args = parser.parse_args()
    return args


def main():
    conf_root = yaml.safe_load(open("./config.yaml"))
    paras = get_cmd().__dict__
    dataset_name = paras["dataset"]
    conf = load_dataset_conf(conf_root, dataset_name)
    conf["dataset"] = dataset_name
    conf["model"] = paras["model"]
    conf["gpu"] = paras["gpu"]
    conf["info"] = paras["info"]

    dataset = Datasets(conf)
    conf["num_users"] = dataset.num_users
    conf["num_bundles"] = dataset.num_bundles
    conf["num_items"] = dataset.num_items

    os.environ["CUDA_VISIBLE_DEVICES"] = conf["gpu"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    conf["device"] = device

    for hp in iter_hyperparam_grid(conf):
        lr, l2_reg, item_level_ratio, bundle_level_ratio, bundle_agg_ratio, embedding_size, num_layers, c_lambda, c_temp = hp
        apply_hyperparams(conf, *hp)
        run_id = build_run_id(conf, *hp)
        model_type = conf["model"]
        run_root = rec_run_dir(conf["dataset"], run_id, model_type)
        log_path = log_dir(conf["dataset"], run_id, model_type)
        log_file = log_file_path(conf["dataset"], run_id, "train.log", model_type)
        run_path = runs_dir(conf["dataset"], run_id, model_type)
        ensure_run_dirs(run_root, log_path, run_path, stages=("rec",))

        ckpt_model = rec_model_path(run_root)
        ckpt_conf = rec_conf_path(run_root)
        skip_train = paras["resume"] and os.path.isfile(ckpt_model)
        run = None if skip_train else SummaryWriter(run_path)

        ModelCls, ViewCls = get_model_view(model_type)
        model = ModelCls(conf, dataset.graphs).to(device)
        adapter = ViewCls(conf, dataset.graphs, model=model)

        best_epoch = 0
        if skip_train:
            adapter.load_rec_state(torch.load(ckpt_model, map_location=device))
            saved = json.load(open(ckpt_conf))
            best_epoch = saved.get("best_epoch", 0)
            print("resume: loaded checkpoint epoch %d from %s" % (best_epoch, ckpt_model))
        else:
            if paras["resume"]:
                print("resume: no checkpoint at %s, training from scratch" % ckpt_model)
            optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=conf["l2_reg"])
            batch_cnt = len(dataset.train_loader)
            test_interval_bs = int(batch_cnt * conf["test_interval"])
            ed_interval_bs = int(batch_cnt * conf["ed_interval"])
            best_metrics, best_perform = init_best_metrics(conf)

            for epoch in range(conf["epochs"]):
                epoch_anchor = epoch * batch_cnt
                model.train()
                pbar = tqdm(enumerate(dataset.train_loader), total=batch_cnt)
                for batch_i, batch in pbar:
                    optimizer.zero_grad()
                    batch = [x.to(device) for x in batch]
                    batch_anchor = epoch_anchor + batch_i
                    ED_drop = conf["aug_type"] == "ED" and (batch_anchor + 1) % ed_interval_bs == 0
                    out = model(batch, ED_drop=ED_drop)
                    if conf["model"] == "CrossCBR_BALF":
                        bpr_loss, c_loss, reg = out
                        loss = bpr_loss + c_loss + reg
                    else:
                        bpr_loss, c_loss, _ = out
                        loss = bpr_loss + c_loss
                    loss.backward()
                    optimizer.step()
                    run.add_scalar("loss", loss.detach(), batch_anchor)
                    pbar.set_description("epoch %d loss %.4f" % (epoch, float(loss.detach())))

                    if (batch_anchor + 1) % test_interval_bs == 0:
                        val_metrics = test_rec(adapter, dataset.val_loader, conf)
                        torch.cuda.empty_cache()
                        gc.collect()
                        test_metrics = test_rec(adapter, dataset.test_loader, conf)
                        metrics = {"val": val_metrics, "test": test_metrics}
                        best_metrics, best_perform, best_epoch = log_metrics(
                            conf,
                            adapter.rec_state_dict(),
                            metrics,
                            run,
                            log_file,
                            ckpt_model,
                            ckpt_conf,
                            epoch,
                            batch_anchor,
                            best_metrics,
                            best_perform,
                            best_epoch,
                        )

            adapter.load_rec_state(torch.load(ckpt_model, map_location=device))
            saved = json.load(open(ckpt_conf))
            best_epoch = saved.get("best_epoch", best_epoch)

        final_metrics = {
            "val": test_rec(adapter, dataset.val_loader, conf),
            "test": test_rec(adapter, dataset.test_loader, conf),
        }
        print_final_metrics("Recommendation Metrics (Best Model, Epoch %d)", conf, final_metrics, best_epoch, log_file)
        eval_model.eval(adapter.model, device, dataset.test_loader, epoch=best_epoch, Test=True)


if __name__ == "__main__":
    main()
