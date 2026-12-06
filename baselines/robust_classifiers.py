#!/usr/bin/env python3
"""Robust classifiers (no imputer), trained with the loop of train_classifiers.py.

--method moddrop    ModDrop (Neverova et al., 2016): a random wavelength (or none) is
                    zeroed per training tree
--method dgd        DGDNet student (Wei et al., 2023): ModDrop + DAD distillation from the
                    frozen complete-input teacher of the same seed

Usage:
    python -m baselines.robust_classifiers --dataset helials --method moddrop
    python -m baselines.robust_classifiers --dataset titan --method dgd --seeds 0 --epochs 2 --tag smoke
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import common as C
import train_classifiers as TC
from train_classifiers import Method, availability, zero_missing

DGD_WEIGHT = 5.0      # lambda_kd_feature; one of the values in TGRS-DGDNet's scripts (0.5-30)


def random_availability(n: int, device) -> torch.Tensor:
    """Uniform over {all, miss 1550, miss 905, miss 532}, per tree."""
    k = torch.randint(0, 4, (n,), device=device)
    a = torch.ones(n, 3, dtype=torch.bool, device=device)
    rows = (k < 3).nonzero().squeeze(1)
    a[rows, k[rows]] = False
    return a


def dad_loss(fs: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
    """DAD loss of TGRS-DGDNet (loss/kd/sp.py): MSE between batch Gram matrices of the
    centred, normalised features. Kept in float32: in float16 the Gram product overflows."""
    with torch.autocast(fs.device.type, enabled=False):
        return _dad_fp32(fs, ft)


def _dad_fp32(fs: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
    def gram(f):
        f = f.flatten(1).float()
        f = f - f.mean(1, keepdim=True)
        n = f.norm(dim=1)
        return (f @ f.t()) / (n[:, None] * n[None, :] + 1e-16)
    return F.mse_loss(gram(fs), gram(ft), reduction="none").sum(1).mean()


class ModDrop(Method):
    name = "moddrop"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.model = C.make_classifier().to(self.device)

    def train_loss(self, pc, y, crit):
        avail = random_availability(len(y), pc.device)
        logits = self.model(zero_missing(pc, avail))
        return crit(logits, y), logits

    def predict(self, pc, missing):
        return self.model(zero_missing(pc, availability(missing, len(pc), pc.device)))


class DGDStudent(ModDrop):
    name = "dgd"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.teacher = C.load_frozen_classifier(self.seed, self.device)

    def train_loss(self, pc, y, crit):
        avail = random_availability(len(y), pc.device)
        fs = self.model.backbone.forward_features(zero_missing(pc, avail))
        logits = self.model.backbone.cls_head(fs)
        with torch.no_grad():
            ft = self.teacher.backbone.forward_features(pc)   # teacher sees the complete tree
        return crit(logits, y) + DGD_WEIGHT * dad_loss(fs, ft), logits

    def val_loss(self, pc, y, crit, missing):
        fs = self.model.backbone.forward_features(
            zero_missing(pc, availability(missing, len(pc), pc.device)))
        ft = self.teacher.backbone.forward_features(pc)
        return crit(self.model.backbone.cls_head(fs), y) + DGD_WEIGHT * dad_loss(fs, ft)


METHODS = {m.name: m for m in (ModDrop, DGDStudent)}


def main():
    TC.main(METHODS, __doc__)


if __name__ == "__main__":
    main()
