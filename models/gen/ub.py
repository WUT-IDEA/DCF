#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

from models.CrossCBR import cal_bpr_loss
from models.FM import FlowVelocity, PopDirectionMLP
from models.decompose import decompose_from_e
from models.gen.pop_tables import build_fm_pop_tables


class UBFlowMatcher(nn.Module):
    KEY = "ub_flow_velocity"
    SCORE_MODE = "pop"  # "pop" | "pref"

    def __init__(self, conf, adapter):
        super().__init__()
        self.conf = conf
        self.device = conf["device"]
        self.embedding_size = conf["embedding_size"]

        object.__setattr__(self, "adapter", adapter)

        tables = build_fm_pop_tables(conf, adapter)
        self.register_buffer("bundle_pop_norm", tables["bundle_pop_norm"], persistent=False)
        self.flow = FlowVelocity(
            self.embedding_size,
            time_dim=int(conf["fm_time_dim"]),
            hidden_mult=float(conf["fm_hidden_mult"]),
        )
        self.pop_mlp = PopDirectionMLP(
            self.embedding_size,
            hidden_mult=float(conf.get("fm_pop_mlp_hidden_mult", conf["fm_hidden_mult"])),
        )
        self._last_dir_stats = {}

    def _sample_k(self):
        return int(self.conf["fm_sample_k"])

    def _noise_std(self):
        return float(self.conf["fm_init_noise_std_ub"])

    def _infer_steps(self):
        return int(self.conf["fm_infer_steps_ub"])

    def _infer_t_end(self):
        return float(self.conf.get("fm_infer_t_end_ub", 1.0))

    def _decompose_t(self):
        return float(self.conf["decompose_t"])

    def predict_velocity(self, x, t):
        return self.flow(x, t)

    def integrate_features(self, n, steps=None, t_end=None):
        steps = int(steps if steps is not None else self._infer_steps())
        t_end = float(t_end if t_end is not None else self._infer_t_end())
        device = self.device
        x = torch.randn(int(n), self.embedding_size, device=device) * self._noise_std()
        if t_end <= 0.0:
            return x
        dt = t_end / max(steps, 1)
        for i in range(steps):
            ti = torch.full((x.shape[0],), i * dt, device=device, dtype=x.dtype)
            v = self.predict_velocity(x, ti)
            x = x + v * dt
        return x

    @torch.no_grad()
    def sample(self, n, steps=None, t_end=None):
        return self.integrate_features(n, steps=steps, t_end=t_end)

    def _unit_dir(self, raw):
        return raw / raw.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)

    def _pop_dir_from_features(self, features):
        return self._unit_dir(self.pop_mlp(features))

    def _bundle_pop_score(self, bundles, e):
        b_pop, _ = decompose_from_e(bundles, e, self._decompose_t())
        return (b_pop * e).sum(dim=-1)

    @torch.no_grad()
    def e_pop_dir_stats(self, steps=None, t_end=None):
        k = self._sample_k()
        features = self.sample(k, steps=steps, t_end=t_end)
        dirs = self._pop_dir_from_features(features)
        e_mean = self._unit_dir(dirs.mean(dim=0, keepdim=True))

        var_per_dim = dirs.var(dim=0)
        cos_sim = dirs @ dirs.t()
        mask = ~torch.eye(k, device=dirs.device, dtype=torch.bool)
        mean_pairwise_cos = cos_sim[mask].mean()
        cos_to_mean = (dirs @ e_mean.t()).squeeze(-1)
        var_cos_to_mean = cos_to_mean.var()

        stats = {
            "dir_var_mean": float(var_per_dim.mean()),
            "dir_var_max": float(var_per_dim.max()),
            "dir_pairwise_cos_mean": float(mean_pairwise_cos),
            "dir_cos_to_mean_mean": float(cos_to_mean.mean()),
            "dir_cos_to_mean_var": float(var_cos_to_mean),
        }
        return e_mean, stats

    @torch.no_grad()
    def e_pop_dir(self, steps=None, t_end=None):
        e, _ = self.e_pop_dir_stats(steps=steps, t_end=t_end)
        return e

    def print_direction_stats(self):
        _, stats = self.e_pop_dir_stats()
        self._last_dir_stats = stats
        parts = ["%s=%.6f" % (k, v) for k, v in stats.items()]
        print("dir stability: " + " ".join(parts))

    def _ub_bpr_bundle_pairs(self, bundle_ids):
        left_ids = bundle_ids[:, 0]
        right_ids = bundle_ids[:, 1]
        left_pop = self.bundle_pop_norm[left_ids]
        right_pop = self.bundle_pop_norm[right_ids]
        left_is_pos = left_pop > right_pop
        tie_mask = left_pop == right_pop
        tie_pick_left = torch.rand(bundle_ids.shape[0], device=bundle_ids.device) < 0.5
        left_is_pos = left_is_pos | (tie_mask & tie_pick_left)
        pos_ids = torch.where(left_is_pos, left_ids, right_ids)
        neg_ids = torch.where(left_is_pos, right_ids, left_ids)
        return pos_ids, neg_ids

    def loss(self, views, bundle_ids):
        bl_bundles = views.ub_bundles
        bs = int(bundle_ids.shape[0])
        pos_ids, neg_ids = self._ub_bpr_bundle_pairs(bundle_ids)
        sampled_ids = torch.stack([pos_ids, neg_ids], dim=1).reshape(-1)

        x1 = bl_bundles.detach()[sampled_ids]
        x0 = torch.randn_like(x1) * self._noise_std()
        t = torch.rand(x1.shape[0], device=x1.device, dtype=x1.dtype)
        tt = t.unsqueeze(-1)
        x_t = (1.0 - tt) * x0 + tt * x1
        v_tgt = x1 - x0
        v_pred = self.predict_velocity(x_t, t)
        l2_loss = (v_pred - v_tgt).pow(2).mean(dim=1).mean()

        b_pos = bl_bundles[pos_ids].detach()
        b_neg = bl_bundles[neg_ids].detach()
        e_pos = self._pop_dir_from_features(self.integrate_features(bs))
        e_neg = self._pop_dir_from_features(self.integrate_features(bs))
        pos_score = self._bundle_pop_score(b_pos, e_pos)
        neg_score = self._bundle_pop_score(b_neg, e_neg)
        bpr_loss = cal_bpr_loss(torch.stack([pos_score, neg_score], dim=1))
        return l2_loss, bpr_loss

    def fm_loss(self, views, bundle_ids):
        l2, bpr = self.loss(views, bundle_ids)
        w_l2 = float(self.conf["fm_l2_lambda"])
        w_bpr = float(self.conf["fm_bpr_lambda"])
        return w_l2 * l2 + w_bpr * bpr, l2, bpr

    def ub_bundle_pop(self, views, steps=None, t_end=None):
        e, stats = self.e_pop_dir_stats(steps=steps, t_end=t_end)
        self._last_dir_stats = stats
        b_pop, _ = decompose_from_e(views.ub_bundles, e, self._decompose_t())
        return b_pop

    def ub_bundle_pref(self, views, steps=None, t_end=None):
        e, stats = self.e_pop_dir_stats(steps=steps, t_end=t_end)
        self._last_dir_stats = stats
        _, b_pref = decompose_from_e(views.ub_bundles, e, self._decompose_t())
        return b_pref

    def score(self, views, user_ids, steps=None, t_end=None, mode=None):
        mode = mode or self.SCORE_MODE
        if mode == "pref":
            bundles = self.ub_bundle_pref(views, steps=steps, t_end=t_end)
        elif mode == "pop":
            bundles = self.ub_bundle_pop(views, steps=steps, t_end=t_end)
        else:
            raise ValueError("score mode must be 'pop' or 'pref', got %r" % mode)
        users = views.ub_users[user_ids.reshape(-1)]
        return users @ bundles.t()
