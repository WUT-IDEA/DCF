#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F

from models.decompose import decompose_from_e
from models.distill.pop import _group_kl


def _ui_bundle_pref(views, e_ui, bundle_ids, decompose_t, agg_graph):
    _, i_pref = decompose_from_e(views.ui_items, e_ui, decompose_t)
    b_pref = torch.matmul(agg_graph, i_pref)
    return b_pref[bundle_ids.reshape(-1)]


def pref_distill_loss(views, ub_fm, ui_fm, users, bundles, conf):
    user_ids = users.reshape(-1)
    bundle_ids = bundles.reshape(-1)

    il_users = views.ui_users[user_ids]
    bl_users = views.ub_users[user_ids]
    bl_bundles = views.ub_bundles[bundle_ids]

    decompose_t = float(conf["decompose_t"])
    e_ub = ub_fm.e_pop_dir()
    e_ui = ui_fm.e_pop_dir()

    _, b_pref_ub = decompose_from_e(bl_bundles, e_ub, decompose_t)
    agg_graph = ub_fm.adapter.bundle_agg_graph(test=False)
    b_pref_ui = _ui_bundle_pref(views, e_ui, bundle_ids, decompose_t, agg_graph)

    logits_ub = (bl_users.detach() * b_pref_ub).sum(dim=-1)
    logits_ui = (il_users.detach() * b_pref_ui).sum(dim=-1)

    T = float(conf.get("pref_distill_temp", conf["pop_distill_temp"]))
    num_groups = int(conf.get("pop_distill_num_groups", 1))
    if num_groups > 1:
        pop_norm = ui_fm.bundle_pop_norm
        group_boundaries = torch.quantile(
            pop_norm, torch.linspace(0, 1, num_groups + 1)[1:-1].to(pop_norm.device)
        )
        kl = _group_kl(logits_ub, logits_ui, T, pop_norm, bundle_ids, group_boundaries)
    else:
        p_ub = F.softmax(logits_ub / T, dim=0).detach()
        log_q_ui = F.log_softmax(logits_ui / T, dim=0)
        kl = F.kl_div(log_q_ui, p_ub, reduction="sum")

    return kl * (T * T)
