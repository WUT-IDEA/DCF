#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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
from models.gen.ub import UBFlowMatcher
from models.gen.ui import UIFlowMatcher
from run_utils import (
    load_dataset_conf,
    iter_hyperparam_grid,
    build_run_id,
    apply_hyperparams,
    rec_run_dir,
    run_dir,
    rec_model_path,
    gen_model_path,
    gen_conf_path,
    log_dir,
    log_file_path,
    runs_dir,
    ensure_run_dirs,
    set_seed,
)
from metrics import init_best_metrics, log_gen_metrics, print_final_metrics, test_with_scorer


def get_cmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", default="0", type=str)
    parser.add_argument("-d", "--dataset", default="iFashion", type=str)
    parser.add_argument("-m", "--model", default="CrossCBR", type=str)
    parser.add_argument("-i", "--info", default="", type=str)
    parser.add_argument("--target", required=True, choices=["ub", "ui"])
    parser.add_argument("--resume", action="store_true", help="skip training if checkpoint exists")
    args = parser.parse_args()
    return args


def main():
    conf_root = yaml.safe_load(open("./config.yaml"))
    args = get_cmd()
    conf = load_dataset_conf(conf_root, args.dataset)
    conf["dataset"] = args.dataset
    conf["model"] = args.model
    conf["gpu"] = args.gpu
    conf["info"] = args.info
    target = args.target
    seed = int(conf.get("seed", 42))
    set_seed(seed)

    dataset = Datasets(conf)
    conf["num_users"] = dataset.num_users
    conf["num_bundles"] = dataset.num_bundles
    conf["num_items"] = dataset.num_items

    os.environ["CUDA_VISIBLE_DEVICES"] = conf["gpu"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    conf["device"] = device

    for hp in iter_hyperparam_grid(conf):
        apply_hyperparams(conf, *hp)
        run_id = build_run_id(conf, *hp)
        model_type = conf["model"]
        rec_root = rec_run_dir(conf["dataset"], run_id, model_type)
        run_root = run_dir(conf["dataset"], run_id, model_type, seed)
        log_path = log_dir(conf["dataset"], run_id, model_type, seed)
        log_file = log_file_path(conf["dataset"], run_id, "gen_%s.log" % target, model_type, seed)
        run_path = runs_dir(conf["dataset"], run_id, model_type, seed)
        ensure_run_dirs(run_root, log_path, run_path, stages=("gen", "distill"))

        _, ViewCls = get_model_view(model_type)
        adapter = ViewCls(conf, dataset.graphs).to(device)
        adapter.load_rec_state(torch.load(rec_model_path(rec_root), map_location=device))
        for p in adapter.embedding_parameters():
            p.requires_grad = False

        if target == "ub":
            fm = UBFlowMatcher(conf, adapter).to(device)
            total_steps = int(conf["gen_steps_ub"])
            gen_lr = float(conf["gen_lr_ub"])
        else:
            fm = UIFlowMatcher(conf, adapter).to(device)
            total_steps = int(conf["gen_steps_ui"])
            gen_lr = float(conf["gen_lr_ui"])

        ckpt_model = gen_model_path(run_root, target)
        ckpt_conf = gen_conf_path(run_root, target)
        skip_train = args.resume and os.path.isfile(ckpt_model)
        run = None if skip_train else SummaryWriter(run_path + "_gen_%s" % target)
        best_step = 0

        adapter.eval()
        if skip_train:
            saved = json.load(open(ckpt_conf))
            best_step = saved.get("best_epoch", 0)
            print("resume: loaded checkpoint step %d from %s" % (best_step, ckpt_model))
        else:
            if args.resume:
                print("resume: no checkpoint at %s, training from scratch" % ckpt_model)
            optimizer = optim.Adam(fm.parameters(), lr=gen_lr, weight_decay=float(conf["gen_l2_reg"]))
            test_every = max(1, int(conf["gen_test_every"]))
            ed_every = max(1, int(total_steps * conf["ed_interval"]))
            best_metrics, best_perform = init_best_metrics(conf)
            best_arp = None
            loader = dataset.gen_train_loader

            fm.train()
            pbar = tqdm(range(total_steps), total=total_steps)
            step = 0
            batch_iter = iter(loader)
            gen_data = dataset.gen_train_data
            curriculum = conf.get("curriculum_enabled", False)
            warmup_ratio = float(conf.get("curriculum_warmup_ratio", 0.5))
            while step < total_steps:
                try:
                    batch = next(batch_iter)
                except StopIteration:
                    batch_iter = iter(loader)
                    batch = next(batch_iter)

                if curriculum:
                    stage = min(step / max(total_steps * warmup_ratio, 1), 1.0)
                    gen_data.stage = stage

                optimizer.zero_grad()
                users, bundles = [x.to(device) for x in batch]
                if conf["aug_type"] == "ED" and (step + 1) % ed_every == 0:
                    adapter.ed_drop()
                views = adapter.propagate()
                loss, l2, bpr = fm.fm_loss(views, bundles)
                loss.backward()
                optimizer.step()
                run.add_scalar("gen/loss", loss.detach(), step)
                run.add_scalar("gen/l2", l2.detach(), step)
                run.add_scalar("gen/bpr", bpr.detach(), step)
                if curriculum:
                    run.add_scalar("gen/curriculum_stage", stage, step)
                    run.add_scalar("gen/curriculum_threshold", gen_data.threshold(stage), step)
                pbar.set_description(
                    "gen_%s step %d loss %.4f l2 %.4f bpr %.4f" % (target, step + 1, float(loss.detach()), float(l2.detach()), float(bpr.detach()))
                )
                pbar.update(1)

                if (step + 1) % test_every == 0 or step + 1 == total_steps:
                    views_eval = adapter.propagate(test=True)

                    def score_fn(user_ids):
                        return fm.score(views_eval, user_ids, mode="pop")

                    metrics = {
                        "val": test_with_scorer(dataset.val_loader, conf, score_fn),
                        "test": test_with_scorer(dataset.test_loader, conf, score_fn, ub_graph=adapter.ub_graph),
                    }
                    fm.print_direction_stats()
                    best_metrics, best_perform, best_step, best_arp = log_gen_metrics(
                        conf,
                        fm.state_dict(),
                        metrics,
                        run,
                        log_file,
                        ckpt_model,
                        ckpt_conf,
                        step,
                        step,
                        best_metrics,
                        best_perform,
                        best_step,
                        best_arp,
                    )
                step += 1
            pbar.close()

        fm.load_state_dict(torch.load(ckpt_model, map_location=device))
        saved = json.load(open(ckpt_conf))
        best_step = saved.get("best_epoch", best_step)
        views_eval = adapter.propagate(test=True)

        def score_fn(user_ids):
            return fm.score(views_eval, user_ids, mode="pop")

        final_metrics = {
            "val": test_with_scorer(dataset.val_loader, conf, score_fn),
            "test": test_with_scorer(dataset.test_loader, conf, score_fn, ub_graph=adapter.ub_graph),
        }
        print_final_metrics("Gen_%s Metrics (Best Step %d)" % (target, best_step), conf, final_metrics, best_step, log_file)


if __name__ == "__main__":
    main()
