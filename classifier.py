"""Point-cloud classifier on one of three backbones (PTv2, DGCNN, PointNet).

CONFIGS holds each backbone's architecture fields (checked against the original YAML
configs by tests/test_models.py). Backbones whose CUDA extension is missing are not
registered.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

import models  # noqa: F401  (registers the backbones)
from models.build import MODELS

DEFAULT_BACKBONE = "PointTransformerV2"

_GENERIC = {"emb_dims": 1024, "dropout": 0.5, "dropout1": 0.5, "dropout2": 0.5,
            "k_neighbors": 20, "k": 20, "num_select": 256, "patch_dim": 64, "depth": 4}

CONFIGS: dict[str, dict[str, Any]] = {
    "PointTransformerV2": {**_GENERIC,
                           "grid_sizes": [0.06, 0.15, 0.375, 0.9375],
                           "enc_depths": [2, 2, 6, 2],
                           "enc_channels": [96, 192, 384, 512],
                           "enc_groups": [12, 24, 48, 64],
                           "drop_path_rate": 0.3},
    "DGCNN": {**_GENERIC},
    "PointNet": {**_GENERIC, "dropout": 0.4, "feature_transform": True},
}


class _BackboneConfig:
    """Config with attribute access and .get(); a missing attribute raises AttributeError."""

    def __init__(self, fields: dict[str, Any]):
        self.__dict__.update(fields)

    def get(self, key: str, default: Any = None) -> Any:
        return self.__dict__.get(key, default)

    def __contains__(self, key: str) -> bool:
        return key in self.__dict__

    def __repr__(self) -> str:
        return f"_BackboneConfig({self.__dict__})"


def build_config(name: str, input_dim: int, num_classes: int, smooth: float) -> dict:
    """The full config of backbone `name` for inputs of `input_dim` channels."""
    return {**CONFIGS[name], "NAME": name, "num_classes": int(num_classes),
            "channels_input": int(input_dim), "input_channels": int(input_dim),
            "label_smoothing": float(smooth)}


class HeliALSClassifier(nn.Module):
    """(B, N, input_dim) point clouds -> (B, num_classes) logits."""

    def __init__(self, cfg):
        super().__init__()
        name = getattr(cfg, "backbone", DEFAULT_BACKBONE)
        if name not in MODELS:
            raise ValueError(f"Backbone {name!r} is not available (installed: "
                             f"{sorted(MODELS)}); its CUDA extension (pointops) is probably "
                             f"missing from this environment.")
        fields = build_config(name, cfg.input_dim, cfg.num_classes, getattr(cfg, "smooth", 0.0))
        self.backbone_name = name
        self.num_classes = fields["num_classes"]
        self.input_dim = fields["channels_input"]
        self.label_smoothing = fields["label_smoothing"]
        self.backbone = MODELS.get(name)(_BackboneConfig(fields))

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        return self.backbone(pc)
