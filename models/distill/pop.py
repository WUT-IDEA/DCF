#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F

from models.decompose import decompose_from_e


def _group_kl(logits_teacher, logits_student, T, bundle_pop, bundle_ids, group_boundaries):
    """KL divergence computed independently within each popularity group.

    Bundles in the batch are assigned to groups by bisecting
    ``group_boundaries``. Softmax and KL are computed per-group so that
    head-vs-head and tail-vs-tail comparisons do not interfere.
    Groups with ≤1 member are skipped (degenerate softmax).
    """
    batch_pop = bundle_pop[bundle_ids.cpu()]
    group_ids = torch.bucketize(batch_pop, group_boundaries)  # values 0..K
    device = logits_teacher.device
    num_groups = len(group_boundaries) + 1
    total_loss = torch.tensor(0.0, device=device)
    n_used = 0

    for g in range(num_groups):
        cpu_mask = group_ids == g
        n = cpu_mask.sum().item()
        if n <= 1:
            continue
        mask = cpu_mask.to(device)
        p_g = F.softmax(logits_teacher[mask] / T, dim=0).detach()
        log_q_g = F.log_softmax(logits_student[mask] / T, dim=0)
        total_loss += F.kl_div(log_q_g, p_g, reduction="sum")
        n_used += 1

    if n_used == 0:
        # degenerate: every group has ≤1 element → fall back to global
        p_all = F.softmax(logits_teacher / T, dim=0).detach()
        log_q_all = F.log_softmax(logits_student / T, dim=0)
        total_loss = F.kl_div(log_q_all, p_all, reduction="sum")

    return total_loss


def pop_distill_loss(views, ub_fm, ui_fm, users, bundles, conf):
    user_ids = users.reshape(-1)
    bundle_ids = bundles.reshape(-1)
    n = bundle_ids.shape[0]
    d = views.ui_bundles.shape[1]

    il_users = views.ui_users[user_ids].unsqueeze(1)
    bl_users = views.ub_users[user_ids].unsqueeze(1)
    bl_bundles = views.ub_bundles[bundle_ids].unsqueeze(1)

    ui_bundle_pop = ui_fm.ui_bundle_pop(views, bundle_ids=bundle_ids, test=False).unsqueeze(1).detach()
    pop_norm = ui_fm.bundle_pop_norm  # [0,1], log1p+power+min-max

    e_ub = ub_fm.e_pop_dir()
    b_bp, _ = decompose_from_e(bl_bundles.reshape(-1, d), e_ub, float(conf["decompose_t"]))
    b_bp = b_bp.view(n, 1, d)

    # ── group boundaries from normalised popularity ──
    num_groups = int(conf.get("pop_distill_num_groups", 1))
    if num_groups > 1:
        group_boundaries = torch.quantile(
            pop_norm, torch.linspace(0, 1, num_groups + 1)[1:-1].to(pop_norm.device)
        )
    else:
        group_boundaries = None

    T = float(conf["pop_distill_temp"])
    logits_ui = (il_users.detach() * ui_bundle_pop).sum(dim=-1).reshape(-1)
    logits_ub = (bl_users.detach() * b_bp).sum(dim=-1).reshape(-1)

    # ── UB → UI: UB's popularity component learns from UI's ──
    if group_boundaries is not None:
        kl_ub = _group_kl(logits_ui, logits_ub, T, pop_norm, bundle_ids, group_boundaries)
    else:
        p_ui = F.softmax(logits_ui / T, dim=0).detach()
        log_q_ub = F.log_softmax(logits_ub / T, dim=0)
        kl_ub = F.kl_div(log_q_ub, p_ui, reduction="sum")

    # ── UI → real: UI's popularity signal learns from ground-truth popularity ──
    T_ui = float(conf.get("pop_distill_temp_real", 1.0))
    batch_pop_norm = pop_norm[bundle_ids.cpu()].to(logits_ui.device)
    logits_ui_s = (il_users * ui_bundle_pop).sum(dim=-1).reshape(-1)  # no detach
    if group_boundaries is not None:
        kl_ui = _group_kl(batch_pop_norm, logits_ui_s, T_ui, pop_norm, bundle_ids, group_boundaries)
    else:
        p_real = F.softmax(batch_pop_norm / T_ui, dim=0).detach()
        log_q_ui = F.log_softmax(logits_ui_s / T_ui, dim=0)
        kl_ui = F.kl_div(log_q_ui, p_real, reduction="sum")
    kl_ui = kl_ui * (T_ui * T_ui)

    return kl_ub * (T * T), kl_ui
