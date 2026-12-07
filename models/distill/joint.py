#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from models.distill.pop import pop_distill_loss
from models.distill.pref import pref_distill_loss


def distill_loss(views, ub_fm, ui_fm, pop_batch, pref_batch, conf):
    users_pop, bundles_pop = pop_batch
    loss_pop_ub, loss_pop_ui = pop_distill_loss(views, ub_fm, ui_fm, users_pop, bundles_pop, conf)
    pop_ub_w = float(conf["pop_distill_lambda"])
    pop_ui_w = float(conf.get("pop_distill_lambda_ui", 0.0))
    pref_w = float(conf.get("pref_distill_lambda", 0.0))

    if pref_w > 0.0:
        users_pref, bundles_pref = pref_batch
        loss_pref = pref_distill_loss(views, ub_fm, ui_fm, users_pref, bundles_pref, conf)
        loss = pop_ub_w * loss_pop_ub + pop_ui_w * loss_pop_ui + pref_w * loss_pref
        return loss, loss_pop_ub, loss_pop_ui, loss_pref

    loss = pop_ub_w * loss_pop_ub + pop_ui_w * loss_pop_ui
    return loss, loss_pop_ub, loss_pop_ui, None
