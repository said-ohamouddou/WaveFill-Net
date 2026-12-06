#!/usr/bin/env python3
"""Fingerprint (parameter count, state_dict shapes, config) of every model the benchmark
builds, to check that code changes build the same models.

    python tests/fingerprint.py OUT.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import common as C                                   # noqa: E402
import classifier                                    # noqa: E402

from wavefill_net import imputers as W               # noqa: E402

BACKBONES = ["PointTransformerV2", "DGCNN", "PointNet"]
IN_DIMS = [16, 12, 7, 6]       # HeliALS full / retrained, Titan full / retrained


def describe(m) -> dict:
    return {"n_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
            "keys": {k: list(v.shape) for k, v in m.state_dict().items()}}


def backbone_config(name: str, in_dim: int) -> dict:
    """The config a backbone is built from."""
    d = dict(classifier.build_config(name, in_dim, C.NUM_CLASSES, C.CLS_RECIPE["label_smoothing"]))
    d.pop("_yaml_source", None)
    return json.loads(json.dumps(d, default=str))


def fingerprint() -> dict:
    out = {"imputers": {}, "backbones": {}}
    for ds in ("helials", "titan"):
        C.init(ds)
        for kind in sorted(W.KINDS):
            out["imputers"][f"{ds}/{kind}"] = describe(W.build(kind))
    old = C.BACKBONE
    try:
        for name in BACKBONES:
            C.BACKBONE = name
            for d in IN_DIMS:
                fp = describe(C.make_classifier(d))
                fp["config"] = backbone_config(name, d)
                out["backbones"][f"{name}/{d}"] = fp
    finally:
        C.BACKBONE = old
    return out


if __name__ == "__main__":
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[1]).write_text(json.dumps(fingerprint(), indent=1))
    print(f"wrote {sys.argv[1]}")
