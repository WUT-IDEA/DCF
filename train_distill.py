#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import gc
import os
import yaml
import json
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import torch
import torch.optim as optim

from utility import Datasets, next_loader_batch
from models.registry import get_model_view
from models.gen.ub import UBFlowMatcher
from models.gen.ui import UIFlowMatcher
from models.distill.joint import distill_loss
from run_utils import (
    load_dataset_conf,
    iter_hyperparam_grid,
    build_run_id,
    apply_hyperparams,
    rec_run_dir,
    run_dir,
    rec_model_path,
    gen_model_path,
    distill_model_path,
    distill_conf_path,
    log_dir,
    log_file_path,
    runs_dir,
    ensure_run_dirs,
    set_seed,
)
from metrics import init_best_metrics, log_metrics, print_final_metrics, test_rec
import eval_model


def get_cmd():
    parser = argparse.ArgumentParser()
    parser.add_argument("-g", "--gpu", default="0", type=str)
    parser.add_argument("-d", "--dataset", default="iFashion", type=str)
    parser.add_argument("-m", "--model", default="CrossCBR", type=str)
    parser.add_argument("-i", "--info", default="", type=str)
    parser.add_argument("-r", "--ratio-gini", type=lambda s: s.lower() in ("true", "1", "yes"), default=True,
                        help="whether to compute Ratio and Gini (default: True)")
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
    conf["compute_ratio_gini"] = args.ratio_gini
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
        log_file = log_file_path(conf["dataset"], run_id, "distill.log", model_type, seed)
        run_path = runs_dir(conf["dataset"], run_id, model_type, seed)
        ensure_run_dirs(run_root, log_path, run_path, stages=("gen", "distill"))

        _, ViewCls = get_model_view(model_type)

        adapter = ViewCls(conf, dataset.graphs).to(device)
        adapter.load_rec_state(torch.load(rec_model_path(rec_root), map_location=device))

        ub_fm = UBFlowMatcher(conf, adapter).to(device)
        ui_fm = UIFlowMatcher(conf, adapter).to(device)
        ub_fm.load_state_dict(torch.load(gen_model_path(run_root, "ub"), map_location=device))
        ui_fm.load_state_dict(torch.load(gen_model_path(run_root, "ui"), map_location=device))

        for p in ub_fm.parameters():
            p.requires_grad = False
        for p in ui_fm.parameters():
            p.requires_grad = False
        for p in adapter.embedding_parameters():
            p.requires_grad = True

        optimizer = optim.Adam(
            adapter.embedding_parameters(),
            lr=float(conf["distill_lr"]),
            weight_decay=float(conf["distill_l2_reg"]),
        )
        run = SummaryWriter(run_path + "_distill")
        total_steps = int(conf["distill_steps"])
        test_every = max(1, int(conf["distill_test_every"]))
        early_stop = int(conf.get("distill_early_stop", 0))
        no_improve = 0
        ed_every = max(1, int(total_steps * conf["ed_interval"]))
        best_metrics, best_perform = init_best_metrics(conf)
        best_step = 0
        ckpt_model = distill_model_path(run_root)
        ckpt_conf = distill_conf_path(run_root)
        pop_loader = dataset.pop_distill_loader
        pref_loader = dataset.pref_distill_loader
        use_pref = float(conf.get("pref_distill_lambda", 0.0)) > 0.0

        adapter.train()
        pbar = tqdm(range(total_steps), total=total_steps)
        step = 0
        pop_iter = iter(pop_loader)
        pref_iter = iter(pref_loader) if use_pref else None

        while step < total_steps:
            (users_pop, bundles_pop), pop_iter = next_loader_batch(pop_iter, pop_loader)
            if use_pref:
                (users_pref, bundles_pref), pref_iter = next_loader_batch(pref_iter, pref_loader)
                pref_batch = (users_pref.to(device), bundles_pref.to(device))
            else:
                pref_batch = None

            optimizer.zero_grad()
            pop_batch = (users_pop.to(device), bundles_pop.to(device))
            if conf["aug_type"] == "ED" and (step + 1) % ed_every == 0:
                adapter.ed_drop()
            views = adapter.propagate()
            loss, loss_pop_ub, loss_pop_ui, loss_pref = distill_loss(views, ub_fm, ui_fm, pop_batch, pref_batch, conf)
            loss.backward()
            optimizer.step()
            run.add_scalar("distill/loss", loss.detach(), step)
            run.add_scalar("distill/pop_ub_loss", loss_pop_ub.detach(), step)
            run.add_scalar("distill/pop_ui_loss", loss_pop_ui.detach(), step)
            if loss_pref is not None:
                run.add_scalar("distill/pref_loss", loss_pref.detach(), step)
            desc = "distill step %d loss %.4f pop_ub %.4f pop_ui %.4f" % (step + 1, float(loss.detach()), float(loss_pop_ub.detach()), float(loss_pop_ui.detach()))
            if loss_pref is not None:
                desc += " pref %.4f" % float(loss_pref.detach())
            pbar.set_description(desc)
            pbar.update(1)

            if (step + 1) % test_every == 0 or step + 1 == total_steps:
                val_metrics = test_rec(adapter, dataset.val_loader, conf)
                torch.cuda.empty_cache()
                gc.collect()
                test_metrics = test_rec(
                    adapter,
                    dataset.test_loader,
                    conf,
                    ub_graph=adapter.ub_graph,
                    head_tail=False,
                )
                metrics = {"val": val_metrics, "test": test_metrics}
                prev_best = best_step
                best_metrics, best_perform, best_step = log_metrics(
                    conf,
                    adapter.rec_state_dict(),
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
                )
                if early_stop > 0:
                    if best_step == prev_best:
                        no_improve += 1
                        if no_improve >= early_stop:
                            print(f"Early stop at step {step + 1} ({no_improve} evals without new best)")
                            break
                    else:
                        no_improve = 0
            step += 1
        pbar.close()

        adapter.load_rec_state(torch.load(ckpt_model, map_location=device))
        saved = json.load(open(ckpt_conf))
        best_step = saved.get("best_epoch", best_step)
        final_val = test_rec(adapter, dataset.val_loader, conf)
        torch.cuda.empty_cache()
        gc.collect()
        final_test = test_rec(
            adapter,
            dataset.test_loader,
            conf,
            ub_graph=adapter.ub_graph,
            head_tail=False,
        )
        final_metrics = {"val": final_val, "test": final_test}
        print_final_metrics("Distill Metrics (Best Step %d)", conf, final_metrics, best_step, log_file)

        del ub_fm, ui_fm, optimizer, run
        gc.collect()
        torch.cuda.empty_cache()
        eval_loader = DataLoader(
            dataset.bundle_test_data,
            batch_size=conf["batch_size_test"],
            shuffle=False,
            num_workers=0,
        )
        eval_model.eval(adapter.model, device, eval_loader, epoch=best_step, Test=True)


if __name__ == "__main__":
    main()
