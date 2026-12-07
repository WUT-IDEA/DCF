#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from datetime import datetime

import numpy as np
import torch

HEAD_TAIL_TOPK = 20


def group_bundles_by_popularity(ub_graph, num_groups=3):
    bundle_popularity = torch.as_tensor(ub_graph.sum(axis=0)).flatten()
    popularity_sorted, sorted_indices = torch.sort(bundle_popularity, descending=True)

    total_popularity = bundle_popularity.sum().item()
    target_group_popularity = total_popularity / num_groups
    groups = []
    current_group = []
    current_sum = 0.0
    group_id = 0

    for i, pop in enumerate(popularity_sorted):
        current_sum += pop.item()
        current_group.append(sorted_indices[i].item())
        if current_sum >= target_group_popularity and group_id < num_groups - 1:
            groups.append(current_group)
            current_group = []
            current_sum = 0.0
            group_id += 1

    if current_group:
        groups.append(current_group)

    popular_bundles = groups[0]
    unpopular_bundles = []
    for grp in groups[1:]:
        unpopular_bundles.extend(grp)
    return popular_bundles, unpopular_bundles


def build_head_tail_indicators(ub_graph, device):
    popular_bundles, unpopular_bundles = group_bundles_by_popularity(ub_graph)
    num_bundles = ub_graph.shape[1]
    head_ind = torch.zeros(num_bundles, dtype=torch.float32)
    tail_ind = torch.zeros(num_bundles, dtype=torch.float32)
    head_ind[popular_bundles] = 1.0
    tail_ind[unpopular_bundles] = 1.0
    return head_ind.to(device), tail_ind.to(device)


def init_head_tail_tmp(topk=HEAD_TAIL_TOPK):
    tmp = {}
    for split in ("head", "tail"):
        tmp[split] = {}
        for m in ("recall", "ndcg"):
            tmp[split][m] = {topk: [0, 0]}
    return tmp


def accumulate_head_tail(tmp, grd, pred_b, head_ind, tail_ind, topk=HEAD_TAIL_TOPK):
    head_grd = grd * head_ind.unsqueeze(0)
    tail_grd = grd * tail_ind.unsqueeze(0)
    head_pred = pred_b - 1e8 * tail_ind.unsqueeze(0)
    tail_pred = pred_b - 1e8 * head_ind.unsqueeze(0)
    accumulate_limited_topk(tmp["head"], head_grd, head_pred, topk, int(head_ind.sum().item()))
    accumulate_limited_topk(tmp["tail"], tail_grd, tail_pred, topk, int(tail_ind.sum().item()))
    return tmp


def accumulate_limited_topk(metrics, grd, pred, topk, max_candidates):
    k = min(topk, pred.shape[1], max_candidates)
    if k <= 0:
        return metrics
    _, col_indice = torch.topk(pred, k)
    row_indice = torch.arange(pred.shape[0], device=pred.device, dtype=torch.long).repeat_interleave(k)
    is_hit = grd[row_indice, col_indice.view(-1)].reshape(-1, k)
    num_pos = grd.sum(dim=1)
    denorm = pred.shape[0] - (num_pos == 0).sum().item()
    metrics["recall"][topk][0] += _hit_recall(num_pos, is_hit)
    metrics["recall"][topk][1] += denorm
    metrics["ndcg"][topk][0] += _hit_ndcg(grd.device, num_pos, is_hit, k)
    metrics["ndcg"][topk][1] += denorm
    return metrics


def finalize_head_tail(tmp, topk=HEAD_TAIL_TOPK):
    out = {}
    for split in ("head", "tail"):
        out[split] = {}
        for m in ("recall", "ndcg"):
            nomina, denorm = tmp[split][m][topk]
            out[split][m] = {topk: nomina / denorm if denorm > 0 else 0.0}
    return out


def write_head_tail_log(run, log_path, step, metrics):
    test_scores = metrics.get("test", {})
    if "head" not in test_scores or "tail" not in test_scores:
        return

    curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    topk = HEAD_TAIL_TOPK
    head_scores = test_scores["head"]
    tail_scores = test_scores["tail"]
    head_str = "%s, Top_%d, Test Head: recall: %f, ndcg: %f" % (
        curr_time, topk, head_scores["recall"][topk], head_scores["ndcg"][topk])
    tail_str = "%s, Top_%d, Test Tail: recall: %f, ndcg: %f" % (
        curr_time, topk, tail_scores["recall"][topk], tail_scores["ndcg"][topk])
    head_str = f"\033[91m{head_str}\033[0m"
    tail_str = f"\033[91m{tail_str}\033[0m"

    log = open(log_path, "a")
    log.write(head_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
    log.write(tail_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
    log.close()
    print(head_str)
    print(tail_str)

    if run is not None:
        for split, scores in (("head", head_scores), ("tail", tail_scores)):
            for m in ("recall", "ndcg"):
                run.add_scalar("%s_%d_%s/Test" % (m, topk, split), scores[m][topk], step)


def init_best_metrics(conf):
    best_metrics = {"val": {"recall": {}, "ndcg": {}}, "test": {"recall": {}, "ndcg": {}}}
    for topk in conf["topk"]:
        for key in best_metrics:
            for metric in best_metrics[key]:
                best_metrics[key][metric][topk] = 0
    best_perform = {"val": {}, "test": {}}
    return best_metrics, best_perform


def write_log(run, log_path, topk, step, metrics):
    curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    val_scores = metrics["val"]
    test_scores = metrics["test"]
    if run is not None:
        for m, val_score in val_scores.items():
            test_score = test_scores[m]
            run.add_scalar("%s_%d/Val" % (m, topk), val_score[topk], step)
            run.add_scalar("%s_%d/Test" % (m, topk), test_score[topk], step)

    val_str = "%s, Top_%d, Val:  recall: %f, ndcg: %f" % (
        curr_time, topk, val_scores["recall"][topk], val_scores["ndcg"][topk])
    test_str = "%s, Top_%d, Test: recall: %f, ndcg: %f" % (
        curr_time, topk, test_scores["recall"][topk], test_scores["ndcg"][topk])
    if topk == 20:
        val_str = f"\033[91m{val_str}\033[0m"
        test_str = f"\033[91m{test_str}\033[0m"

    log = open(log_path, "a")
    log.write(val_str + "\n")
    log.write(test_str + "\n")
    log.close()
    print(val_str)
    print(test_str)


def print_final_metrics(title, conf, metrics, best_step, log_path):
    print("=" * 100)
    print(title % best_step if "%" in title else title)
    curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log = open(log_path, "a")
    log.write("=" * 50 + "\n")
    log.write((title % best_step if "%" in title else title) + "\n")
    test_arp = metrics["test"].get("arp")
    for topk in conf["topk"]:
        val_str = "%s, Top_%d, Val:  recall: %f, ndcg: %f" % (
            curr_time, topk, metrics["val"]["recall"][topk], metrics["val"]["ndcg"][topk])
        test_str = "%s, Top_%d, Test: recall: %f, ndcg: %f" % (
            curr_time, topk, metrics["test"]["recall"][topk], metrics["test"]["ndcg"][topk])
        if topk == 20:
            val_str = f"\033[91m{val_str}\033[0m"
            test_str = f"\033[91m{test_str}\033[0m"
        print(val_str)
        print(test_str)
        log.write(val_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
        log.write(test_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
    if test_arp is not None:
        arp_str = "%s, Test ARP: %f" % (curr_time, test_arp)
        arp_str = f"\033[91m{arp_str}\033[0m"
        print(arp_str)
        log.write(arp_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
    test_ratio = metrics["test"].get("ratio")
    if test_ratio is not None:
        ratio_str = "%s, Test Ratio: %f" % (curr_time, test_ratio)
        ratio_str = f"\033[91m{ratio_str}\033[0m"
        print(ratio_str)
        log.write(ratio_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
    test_gini = metrics["test"].get("gini")
    if test_gini is not None:
        gini_str = "%s, Test Gini: %f" % (curr_time, test_gini)
        gini_str = f"\033[91m{gini_str}\033[0m"
        print(gini_str)
        log.write(gini_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
    write_head_tail_log(None, log_path, best_step, metrics)
    log.close()


def log_metrics(conf, save_state, metrics, run, log_path, checkpoint_model_path, checkpoint_conf_path, epoch, batch_anchor, best_metrics, best_perform, best_epoch):
    for topk in conf["topk"]:
        write_log(run, log_path, topk, batch_anchor, metrics)
    write_head_tail_log(run, log_path, batch_anchor, metrics)

    log = open(log_path, "a")
    curr_arp = metrics["test"].get("arp")
    if curr_arp is not None:
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        arp_str = "%s, Test ARP: %f" % (curr_time, curr_arp)
        arp_str = f"\033[91m{arp_str}\033[0m"
        print(arp_str)
        log.write(arp_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
        if run is not None:
            run.add_scalar("arp/Test", curr_arp, batch_anchor)

    curr_ratio = metrics["test"].get("ratio")
    if curr_ratio is not None:
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ratio_str = "%s, Test Ratio: %f" % (curr_time, curr_ratio)
        ratio_str = f"\033[91m{ratio_str}\033[0m"
        print(ratio_str)
        log.write(ratio_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
        if run is not None:
            run.add_scalar("ratio/Test", curr_ratio, batch_anchor)

    curr_gini = metrics["test"].get("gini")
    if curr_gini is not None:
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        gini_str = "%s, Test Gini: %f" % (curr_time, curr_gini)
        gini_str = f"\033[91m{gini_str}\033[0m"
        print(gini_str)
        log.write(gini_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
        if run is not None:
            run.add_scalar("gini/Test", curr_gini, batch_anchor)

    topk_ = 20
    print("top%d as the final evaluation standard" % topk_)
    if metrics["test"]["recall"][topk_] > best_metrics["test"]["recall"][topk_] and metrics["test"]["ndcg"][topk_] > best_metrics["test"]["ndcg"][topk_]:
        best_epoch = epoch
        torch.save(save_state, checkpoint_model_path)
        dump_conf = dict(conf)
        del dump_conf["device"]
        dump_conf["best_epoch"] = best_epoch
        dump_conf["best_metrics"] = {
            key: {metric: {str(topk): metrics[key][metric][topk] for topk in conf["topk"]}
                  for metric in metrics[key] if metric in ("recall", "ndcg")}
            for key in metrics
        }
        if curr_arp is not None:
            dump_conf["best_arp"] = curr_arp
        if curr_ratio is not None:
            dump_conf["best_ratio"] = curr_ratio
        if curr_gini is not None:
            dump_conf["best_gini"] = curr_gini
        json.dump(dump_conf, open(checkpoint_conf_path, "w"))
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for topk in conf["topk"]:
            for key, res in best_metrics.items():
                for metric in res:
                    best_metrics[key][metric][topk] = metrics[key][metric][topk]
            best_perform["test"][topk] = "%s, Best in epoch %d, TOP %d: REC_T=%.5f, NDCG_T=%.5f" % (
                curr_time, best_epoch, topk, best_metrics["test"]["recall"][topk], best_metrics["test"]["ndcg"][topk])
            best_perform["val"][topk] = "%s, Best in epoch %d, TOP %d: REC_V=%.5f, NDCG_V=%.5f" % (
                curr_time, best_epoch, topk, best_metrics["val"]["recall"][topk], best_metrics["val"]["ndcg"][topk])
            if topk == 20:
                best_perform["val"][topk] = f"\033[94m{best_perform['val'][topk]}\033[0m"
                best_perform["test"][topk] = f"\033[94m{best_perform['test'][topk]}\033[0m"
            print(best_perform["val"][topk])
            print(best_perform["test"][topk])
            log.write(best_perform["val"][topk] + "\n")
            log.write(best_perform["test"][topk] + "\n")
    log.close()
    return best_metrics, best_perform, best_epoch


def test_rec(adapter, dataloader, conf, ub_graph=None, head_tail=False):
    tmp_metrics = {}
    for m in ["recall", "ndcg"]:
        tmp_metrics[m] = {}
        for topk in conf["topk"]:
            tmp_metrics[m][topk] = [0, 0]

    device = conf["device"]
    top_20_recs = {}
    head_tail_tmp = init_head_tail_tmp() if head_tail and ub_graph is not None else None
    head_ind = tail_ind = None
    if head_tail_tmp is not None:
        head_ind, tail_ind = build_head_tail_indicators(ub_graph, device)
    adapter.eval()
    rs = adapter.model.propagate(test=True)
    for users, ground_truth_u_b, train_mask_u_b in dataloader:
        pred_b = adapter.score(users.to(device), propagate_result=rs)
        pred_b -= 1e8 * train_mask_u_b.to(device)
        tmp_metrics = get_metrics(tmp_metrics, ground_truth_u_b, pred_b, conf["topk"])
        if head_tail_tmp is not None:
            accumulate_head_tail(
                head_tail_tmp,
                ground_truth_u_b.to(device),
                pred_b,
                head_ind,
                tail_ind,
            )
        if ub_graph is not None:
            _, top_20_indices = torch.topk(pred_b, 20, dim=1)
            for user, top_bundles in zip(users.cpu().tolist(), top_20_indices.cpu().tolist()):
                top_20_recs[user] = [(bundle, 0.0) for bundle in top_bundles]

    metrics = {}
    for m, topk_res in tmp_metrics.items():
        metrics[m] = {}
        for topk, res in topk_res.items():
            metrics[m][topk] = res[0] / res[1]
    if ub_graph is not None and top_20_recs:
        metrics["arp"] = compute_arp(top_20_recs, ub_graph)
        if conf.get("compute_ratio_gini", True):
            metrics["ratio"] = compute_popular_ratio(top_20_recs, ub_graph)
            metrics["gini"] = compute_rec_gini(top_20_recs, ub_graph.shape[1])
    if head_tail_tmp is not None:
        metrics.update(finalize_head_tail(head_tail_tmp))
    return metrics


def compute_arp(top_recs, ub_graph):
    bundle_popularity = torch.as_tensor(ub_graph.sum(axis=0)).flatten()
    total_popularity = 0.0
    total_recommendation = 0
    for recs in top_recs.values():
        for bundle, _ in recs:
            total_popularity += bundle_popularity[bundle].item()
            total_recommendation += 1
    return total_popularity / total_recommendation


def calculate_gini(popularity):
    nonzero_pop = popularity[popularity > 0]
    sorted_pop = np.sort(nonzero_pop)
    n = len(sorted_pop)
    if n == 0:
        return 0.0
    indices = np.arange(1, n + 1)
    numerator = np.sum((2 * indices - n - 1) * sorted_pop)
    denominator = n * sorted_pop.sum()
    return float(numerator / denominator) if denominator > 0 else 0.0


def compute_popular_ratio(top_20_recs, ub_graph):
    popular_bundles, _ = group_bundles_by_popularity(ub_graph)
    popular_set = set(popular_bundles)
    total_pop, total_recs = 0, 0
    for recs in top_20_recs.values():
        for bundle, _ in recs:
            if bundle in popular_set:
                total_pop += 1
            total_recs += 1
    return total_pop / total_recs if total_recs > 0 else 0.0


def compute_rec_gini(top_20_recs, n_bundles):
    rec_counts = np.zeros(n_bundles)
    for recs in top_20_recs.values():
        for bundle, _ in recs:
            rec_counts[bundle] += 1
    return calculate_gini(rec_counts)


def test_with_scorer(dataloader, conf, score_fn, ub_graph=None, head_tail=False):
    tmp_metrics = {}
    for m in ["recall", "ndcg"]:
        tmp_metrics[m] = {}
        for topk in conf["topk"]:
            tmp_metrics[m][topk] = [0, 0]

    device = conf["device"]
    top_20_recs = {}
    head_tail_tmp = init_head_tail_tmp() if head_tail and ub_graph is not None else None
    head_ind = tail_ind = None
    if head_tail_tmp is not None:
        head_ind, tail_ind = build_head_tail_indicators(ub_graph, device)
    for users, ground_truth_u_b, train_mask_u_b in dataloader:
        users = users.to(device)
        pred_b = score_fn(users)
        pred_b -= 1e8 * train_mask_u_b.to(device)
        tmp_metrics = get_metrics(tmp_metrics, ground_truth_u_b, pred_b, conf["topk"])
        if head_tail_tmp is not None:
            accumulate_head_tail(
                head_tail_tmp,
                ground_truth_u_b.to(device),
                pred_b,
                head_ind,
                tail_ind,
            )
        if ub_graph is not None:
            _, top_20_indices = torch.topk(pred_b, 20, dim=1)
            for user, top_bundles in zip(users.cpu().tolist(), top_20_indices.cpu().tolist()):
                top_20_recs[user] = [(bundle, 0.0) for bundle in top_bundles]

    metrics = {}
    for m, topk_res in tmp_metrics.items():
        metrics[m] = {}
        for topk, res in topk_res.items():
            metrics[m][topk] = res[0] / res[1]
    if ub_graph is not None and top_20_recs:
        metrics["arp"] = compute_arp(top_20_recs, ub_graph)
        if conf.get("compute_ratio_gini", True):
            metrics["ratio"] = compute_popular_ratio(top_20_recs, ub_graph)
            metrics["gini"] = compute_rec_gini(top_20_recs, ub_graph.shape[1])
    if head_tail_tmp is not None:
        metrics.update(finalize_head_tail(head_tail_tmp))
    return metrics


def log_gen_metrics(conf, save_state, metrics, run, log_path, checkpoint_model_path, checkpoint_conf_path, epoch, batch_anchor, best_metrics, best_perform, best_epoch, best_arp=None):
    for topk in conf["topk"]:
        write_log(run, log_path, topk, batch_anchor, metrics)

    log = open(log_path, "a")
    curr_arp = metrics["test"].get("arp")
    if curr_arp is not None:
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        arp_str = "%s, Test ARP: %f" % (curr_time, curr_arp)
        arp_str = f"\033[91m{arp_str}\033[0m"
        print(arp_str)
        log.write(arp_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
        if run is not None:
            run.add_scalar("arp/Test", curr_arp, batch_anchor)

    curr_ratio = metrics["test"].get("ratio")
    if curr_ratio is not None:
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ratio_str = "%s, Test Ratio: %f" % (curr_time, curr_ratio)
        ratio_str = f"\033[91m{ratio_str}\033[0m"
        print(ratio_str)
        log.write(ratio_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
        if run is not None:
            run.add_scalar("ratio/Test", curr_ratio, batch_anchor)

    curr_gini = metrics["test"].get("gini")
    if curr_gini is not None:
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        gini_str = "%s, Test Gini: %f" % (curr_time, curr_gini)
        gini_str = f"\033[91m{gini_str}\033[0m"
        print(gini_str)
        log.write(gini_str.replace("\033[91m", "").replace("\033[0m", "") + "\n")
        if run is not None:
            run.add_scalar("gini/Test", curr_gini, batch_anchor)

    print("ARP as the final evaluation standard for gen model selection")
    is_better = curr_arp is not None and (best_arp is None or curr_arp > best_arp)
    if is_better:
        best_epoch = epoch
        best_arp = curr_arp
        torch.save(save_state, checkpoint_model_path)
        dump_conf = dict(conf)
        del dump_conf["device"]
        dump_conf["best_epoch"] = best_epoch
        dump_conf["best_arp"] = best_arp
        if curr_ratio is not None:
            dump_conf["best_ratio"] = curr_ratio
        if curr_gini is not None:
            dump_conf["best_gini"] = curr_gini
        dump_conf["best_metrics"] = {
            key: {metric: {str(topk): metrics[key][metric][topk] for topk in conf["topk"]}
                  for metric in ("recall", "ndcg")}
            for key in ("val", "test")
        }
        json.dump(dump_conf, open(checkpoint_conf_path, "w"))
        curr_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for topk in conf["topk"]:
            for key, res in best_metrics.items():
                for metric in res:
                    best_metrics[key][metric][topk] = metrics[key][metric][topk]
            best_perform["test"][topk] = "%s, Best in epoch %d, TOP %d: REC_T=%.5f, NDCG_T=%.5f, ARP_T=%.5f" % (
                curr_time, best_epoch, topk, best_metrics["test"]["recall"][topk], best_metrics["test"]["ndcg"][topk], best_arp)
            best_perform["val"][topk] = "%s, Best in epoch %d, TOP %d: REC_V=%.5f, NDCG_V=%.5f" % (
                curr_time, best_epoch, topk, best_metrics["val"]["recall"][topk], best_metrics["val"]["ndcg"][topk])
            if topk == 20:
                best_perform["val"][topk] = f"\033[94m{best_perform['val'][topk]}\033[0m"
                best_perform["test"][topk] = f"\033[94m{best_perform['test'][topk]}\033[0m"
            print(best_perform["val"][topk])
            print(best_perform["test"][topk])
            log.write(best_perform["val"][topk] + "\n")
            log.write(best_perform["test"][topk] + "\n")
    log.close()
    return best_metrics, best_perform, best_epoch, best_arp


def get_metrics(metrics, grd, pred, topks):
    max_topk = max(topks)
    _, col_indice = torch.topk(pred, max_topk)
    row_indice = torch.arange(pred.shape[0], device=pred.device, dtype=torch.long).repeat_interleave(max_topk)
    is_hit_full = grd[row_indice.cpu(), col_indice.cpu().view(-1)].reshape(-1, max_topk)

    num_pos = grd.sum(dim=1)
    denorm = pred.shape[0] - (num_pos == 0).sum().item()

    for topk in topks:
        is_hit = is_hit_full[:, :topk]
        metrics["recall"][topk][0] += _hit_recall(num_pos, is_hit)
        metrics["recall"][topk][1] += denorm
        metrics["ndcg"][topk][0] += _hit_ndcg(grd.device, num_pos, is_hit, topk)
        metrics["ndcg"][topk][1] += denorm
    return metrics


def _hit_recall(num_pos, is_hit):
    epsilon = 1e-8
    hit_cnt = is_hit.sum(dim=1)
    return (hit_cnt / (num_pos + epsilon)).sum().item()


def _hit_ndcg(device, num_pos, is_hit, topk):
    def _dcg(hit):
        weights = 1.0 / torch.log2(torch.arange(2, topk + 2, device=device, dtype=torch.float))
        return (hit * weights).sum(-1)

    def _idcg(num_pos):
        hit = torch.zeros(topk, dtype=torch.float, device=device)
        hit[:num_pos] = 1
        return _dcg(hit)

    IDCGs = torch.empty(1 + topk, dtype=torch.float, device=device)
    IDCGs[0] = 1
    for i in range(1, topk + 1):
        IDCGs[i] = _idcg(i)

    clamped = num_pos.clamp(0, topk).to(torch.long)
    dcg = _dcg(is_hit)
    ndcg = dcg / IDCGs[clamped]
    return ndcg.sum().item()
