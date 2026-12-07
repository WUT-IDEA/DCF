#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model registry: map model type name -> (ModelClass, ViewClass).

Register new models here; training scripts do not need to change.
"""

from models.views.base import DualViewRec

_registry: dict[str, tuple[type, type[DualViewRec]]] = {}


def register_model(name: str, model_cls: type, view_cls: type[DualViewRec]):
    """Register a model type.

    Args:
        name: Model type name (CLI / checkpoint path).
        model_cls: Underlying model class (e.g. CrossCBR_BALF).
        view_cls: DualViewRec adapter class (e.g. CrossCBRViews).
    """
    _registry[name] = (model_cls, view_cls)


def get_model_view(name: str) -> tuple[type, type[DualViewRec]]:
    """Return (model_cls, view_cls)."""
    if name not in _registry:
        available = list(_registry.keys())
        raise KeyError(
            f"Unknown model type '{name}'. Available: {available}"
        )
    return _registry[name]


def list_models() -> list[str]:
    return list(_registry.keys())


# Pre-registered models

from models.CrossCBR import CrossCBR
from models.CrossCBR_BALF import CrossCBR_BALF
from models.views.crosscbr import CrossCBRViews

register_model("CrossCBR", CrossCBR, CrossCBRViews)
register_model("CrossCBR_BALF", CrossCBR_BALF, CrossCBRViews)
