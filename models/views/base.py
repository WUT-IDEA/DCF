#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn as nn


@dataclass
class PropagatedViews:
    ui_users: torch.Tensor
    ui_items: torch.Tensor
    ui_bundles: torch.Tensor
    ub_users: torch.Tensor
    ub_bundles: torch.Tensor


class DualViewRec(nn.Module):
    """Model-agnostic dual-view (UI + UB) bundle recommender interface.

    Any dual-view recommender that implements this interface can plug into
    the FlowMatcher generation + distillation pipeline.
    """

    embedding_size: int
    num_users: int
    num_bundles: int
    num_items: int

    @property
    def ub_graph(self):
        """User-bundle interaction graph (scipy.sparse / numpy)."""
        raise NotImplementedError

    @property
    def bi_graph(self):
        """Bundle-item affiliation graph (scipy.sparse / numpy)."""
        raise NotImplementedError

    @property
    def device(self) -> torch.device:
        raise NotImplementedError

    def bundle_agg_graph(self, test: bool = False):
        """Bundle->item aggregation matrix (normalized torch sparse).

        test=True: no-dropout version for evaluation.
        test=False: training version (may include edge dropout).
        """
        raise NotImplementedError

    def propagate(self, test: bool = False) -> PropagatedViews:
        """Run GCN propagation; return UI/UB user/item/bundle embeddings."""
        raise NotImplementedError

    def ed_drop(self):
        """Resample edge-dropout graphs (ED augmentation only)."""
        raise NotImplementedError

    def score(self, user_ids: torch.Tensor,
              propagate_result: Optional[PropagatedViews] = None) -> torch.Tensor:
        """Predict scores for given users over all bundles.

        Returns a [num_users, num_bundles] score matrix.
        """
        raise NotImplementedError

    def embedding_parameters(self) -> Sequence[nn.Parameter]:
        """Embedding parameters updated by distillation / fine-tuning."""
        raise NotImplementedError

    def rec_state_dict(self) -> dict:
        """Full recommender state_dict for saving."""
        raise NotImplementedError

    def load_rec_state(self, state_dict: dict):
        """Load recommender parameters from state_dict."""
        raise NotImplementedError
