"""Checkpoint rules: classifiers and WaveFill-Net keep the epoch with the highest
validation OA (ties -> lower validation loss); WaveFill-Net also keeps the epoch with the
lowest validation feature loss. ReMasker / DiffPuter keep the lowest-loss rule."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import common as C
import train_classifiers as TC
from wavefill_net import train as WT

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = torch.device("cuda")


def test_best_tracker_max_oa_tie_lower_loss():
    m = torch.nn.Linear(1, 1)
    b = C.BestTracker(maximize=True)
    assert b.update(0.5, 0, m, tie=1.0)
    assert b.update(0.6, 1, m, tie=1.2)
    assert b.update(0.6, 2, m, tie=1.1)          # same OA, lower loss -> kept
    assert not b.update(0.6, 3, m, tie=1.3)      # same OA, higher loss
    assert not b.update(0.55, 4, m, tie=0.1)     # lower OA, whatever the loss
    r = C.BestTracker(b.state())                 # resumed tracker keeps the rule
    assert not r.update(0.6, 5, m, tie=1.1)      # full tie -> the first one stays
    assert r.update(0.7, 6, m, tie=9.0) and r.step == 6


def test_best_tracker_default_is_lowest_loss():
    m = torch.nn.Linear(1, 1)
    b = C.BestTracker()
    assert b.update(1.0, 0, m) and b.update(0.5, 1, m) and not b.update(0.5, 2, m)
    assert b.step == 1


def oa_then_loss(history, oa_of, loss_key):
    """Index of the epoch the OA rule must keep: highest OA, then lowest loss, then first."""
    return min(range(len(history)), key=lambda i: (-oa_of(history[i]), history[i][loss_key], i))


@GPU
def test_classifier_keeps_highest_val_oa(tmp_path, monkeypatch):
    C.init("titan")
    monkeypatch.setattr(C, "CLS_RUNS", tmp_path)
    g = torch.Generator().manual_seed(0)
    X = torch.rand(40, 1024, C.SPEC.input_dim, generator=g)
    y = torch.randint(0, C.NUM_CLASSES, (40,), generator=g)
    data = {"train": (X[:32], y[:32]), "val": (X[32:], y[32:])}
    args = SimpleNamespace(method="full", tag="", epochs=4, tau=1.0, force=False)
    TC.train_one(args, 0, None, data, DEV)
    rd = tmp_path / "full" / "seed0"
    hist = json.loads((rd / "history.json").read_text())
    kept = torch.load(rd / "model.pt", map_location="cpu", weights_only=False)
    want = oa_then_loss(hist, lambda h: np.mean(list(h["val_oa"].values())), "val_loss")
    assert kept["best_epoch"] == want
    assert kept["budget"]["select"] == C.OA_SELECT


@GPU
def test_imputer_keeps_both_checkpoints(tmp_path, monkeypatch):
    C.init("titan")
    monkeypatch.setattr(C, "RUNS", tmp_path)
    monkeypatch.setattr(C, "CLS_RUNS", tmp_path / "ptv2")
    torch.manual_seed(0)
    clf = C.make_classifier().to(DEV).eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    monkeypatch.setattr(C, "load_frozen_classifier", lambda seed, device: clf)
    monkeypatch.setattr(C, "classifier_id", lambda seed: "clf")
    g = torch.Generator().manual_seed(0)
    data = {"train": (torch.rand(32, 1024, C.SPEC.input_dim, generator=g), torch.zeros(32).long()),
            "val": (torch.rand(8, 1024, C.SPEC.input_dim, generator=g),
                    torch.randint(0, C.NUM_CLASSES, (8,), generator=g))}
    args = SimpleNamespace(method="mlp", tag="", epochs=4, loss="feat", force=False)
    _, st = WT.train_one(args, 0, data, DEV)
    hist = json.loads((tmp_path / "ptv2" / "imputers" / "mlp" / "seed0" / "history.json").read_text())
    assert st["best_epoch"] == oa_then_loss(hist, lambda h: np.mean(list(h["val_oa"].values())), "val_feat")
    assert st["feat_epoch"] == min(range(len(hist)), key=lambda i: (hist[i]["val_feat"], i))
    assert st["feat_state"] is not None and st["budget"]["select"] == C.OA_SELECT


@GPU
def test_remasker_selects_by_val_oa(tmp_path, monkeypatch):
    """ReMasker keeps a snapshot at every validation step; the reported one has the highest
    validation OA through the frozen classifier (ties -> lower validation loss)."""
    from baselines import remasker as RM
    C.init("titan")
    RM.COLS[:] = C.SPEC.imputer_cols
    monkeypatch.setattr(C, "REMASKER_VAL_EVERY", 10)
    g = torch.Generator().manual_seed(0)
    rows = torch.rand(4096, len(RM.COLS), generator=g)
    val_rows = torch.rand(512, len(RM.COLS), generator=g)
    args = SimpleNamespace(steps=30, batch_size=256, lr=1e-3, force=False)
    _, st = RM.train(args, 0, rows, val_rows, DEV, tmp_path)
    assert sorted(st["snapshots"]) == [10, 20, 30]
    torch.manual_seed(0)
    clf = C.make_classifier().to(DEV).eval()
    Xva = torch.rand(6, 1024, C.SPEC.input_dim, generator=g)
    yva = torch.randint(0, C.NUM_CLASSES, (6,), generator=g)
    lo, hi = torch.zeros(len(RM.COLS), device=DEV), torch.ones(len(RM.COLS), device=DEV)
    sel = RM.select_by_oa(st, clf, Xva, yva, lo, hi, DEV)
    loss = {h["step"]: h["val_loss"] for h in st["history"]}
    want = min(sel["val_oa_by_step"], key=lambda k: (-sel["val_oa_by_step"][k], loss[k], k))
    assert sel["step"] == want and sel["val_loss"] == loss[want]
    assert set(sel["val_oa_by_step"]) == {10, 20, 30}
    assert default_select() == C.OA_SELECT


def default_select():
    from baselines import remasker as RM
    return RM.default_budget()["select"]
