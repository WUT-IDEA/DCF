#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from models.CrossCBR import CrossCBR
from models.views.base import DualViewRec, PropagatedViews


class CrossCBRViews(DualViewRec):
    """DualViewRec adapter for CrossCBR-family models."""

    MODEL_TYPE = "CrossCBR"

    def __init__(self, conf, graphs, model=None):
        super().__init__()
        self.conf = conf
        if model is None:
            model = CrossCBR(conf, graphs)
        self.model = model

    @property
    def embedding_size(self):
        return self.model.embedding_size

    @property
    def num_users(self):
        return self.model.num_users

    @property
    def num_bundles(self):
        return self.model.num_bundles

    @property
    def num_items(self):
        return self.model.num_items

    @property
    def ub_graph(self):
        return self.model.ub_graph

    @property
    def ui_graph(self):
        return self.model.ui_graph

    @property
    def bi_graph(self):
        return self.model.bi_graph

    @property
    def device(self):
        return self.model.device

    def propagate(self, test=False) -> PropagatedViews:
        users_feature, bundles_feature, il_items = self.model.propagate(test=test)
        il_users, bl_users = users_feature
        il_bundles, bl_bundles = bundles_feature
        return PropagatedViews(
            ui_users=il_users,
            ui_items=il_items,
            ui_bundles=il_bundles,
            ub_users=bl_users,
            ub_bundles=bl_bundles,
        )

    def ed_drop(self):
        self.model.get_item_level_graph()
        self.model.get_bundle_level_graph()
        self.model.get_bundle_agg_graph()

    def score(self, user_ids, propagate_result=None):
        if propagate_result is None:
            propagate_result = self.model.propagate(test=True)
        return self.model.evaluate(propagate_result, user_ids)

    def embedding_parameters(self):
        return [
            self.model.users_feature,
            self.model.bundles_feature,
            self.model.items_feature,
        ]

    def bundle_agg_graph(self, test=False):
        if test:
            return self.model.bundle_agg_graph_ori
        return self.model.bundle_agg_graph

    def load_rec_state(self, state_dict):
        self.model.load_state_dict(state_dict)

    def rec_state_dict(self):
        return self.model.state_dict()
