"""An interrupted run resumes and ends as an uninterrupted one (tiny models, synthetic data)."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import common as C
from baselines import diffputer_fill as DP
from baselines import remasker as RM
from wavefill_net import train as WT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEV = torch.device("cuda")


class Interrupted(Exception):
    pass


def interrupt_after_first_save(monkeypatch):
    """Make the first common.save_resume write its file, then stop the run."""
    real = C.save_resume
    calls = []

    def save_then_stop(path, **state):
        real(path, **state)
        calls.append(path)
        if len(calls) == 1:
            raise Interrupted
    monkeypatch.setattr(C, "save_resume", save_then_stop)
    return calls


def same_log(a, b, keys):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for k in keys:
            assert x[k] == pytest.approx(y[k], rel=1e-5, abs=1e-7), (k, x, y)


# ------------------------------------------------------------------ ReMasker
def remasker_run(tmp_path, name, monkeypatch=None):
    C.init("titan")
    RM.COLS[:] = C.SPEC.imputer_cols
    g = torch.Generator().manual_seed(1)
    rows = torch.rand(4096, len(RM.COLS), generator=g)
    val = torch.rand(512, len(RM.COLS), generator=g)
    args = SimpleNamespace(steps=30, batch_size=256, lr=1e-3, force=False)
    rd = tmp_path / name
    rd.mkdir()
    if monkeypatch is not None:
        interrupt_after_first_save(monkeypatch)
        with pytest.raises(Interrupted):
            RM.train(args, 0, rows, val, DEV, rd)
        assert (rd / "last.pt").exists()
        monkeypatch.undo()
    model, st = RM.train(args, 0, rows, val, DEV, rd)
    assert not (rd / "last.pt").exists()
    return st


def test_remasker_resume_same_log(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "REMASKER_VAL_EVERY", 10)
    a = remasker_run(tmp_path, "a")
    with monkeypatch.context() as m:
        b = remasker_run(tmp_path, "b", m)
    assert [h["step"] for h in b["history"]] == [10, 20, 30]
    same_log(a["history"], b["history"], ["loss", "val_loss"])
    assert a["best_step"] == b["best_step"]


# ------------------------------------------------------------------ DiffPuter
def diffputer_run(tmp_path, name, monkeypatch=None):
    C.init("titan")
    DP.COLS[:] = C.SPEC.imputer_cols
    rng = np.random.default_rng(1)
    z = rng.standard_normal((8192, len(DP.COLS))).astype(np.float32) / 2
    zv = rng.standard_normal((1024, len(DP.COLS))).astype(np.float32) / 2
    a = SimpleNamespace(hid=64, max_steps=20)            # 2 steps per epoch, 10 epochs
    ckpt = tmp_path / name / "model.pt"
    ckpt.parent.mkdir()
    C.set_seed(0)
    if monkeypatch is not None:
        interrupt_after_first_save(monkeypatch)
        with pytest.raises(Interrupted):
            DP.m_step(z, zv, a, DEV, ckpt, "sig")
        monkeypatch.undo()
    _, _, st = DP.m_step(z, zv, a, DEV, ckpt, "sig")
    assert not DP.resume_path(ckpt).exists()
    return st


def test_diffputer_resume_same_log(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DIFFPUTER_VAL_EVERY", 4)
    a = diffputer_run(tmp_path, "a")
    with monkeypatch.context() as m:
        b = diffputer_run(tmp_path, "b", m)
    assert [h["epoch"] for h in b["history"]] == [3, 7, 9]
    same_log(a["history"], b["history"], ["loss", "val_loss"])


def test_diffputer_other_split_refused(tmp_path):
    C.init("titan")
    DP.COLS[:] = C.SPEC.imputer_cols
    ckpt = tmp_path / "model.pt"
    torch.save({"model_state": {}, "train_signature": "other"}, ckpt)
    a = SimpleNamespace(hid=64, max_steps=20)
    z = np.zeros((16, len(DP.COLS)), np.float32)
    with pytest.raises(SystemExit, match="model.pt"):
        DP.m_step(z, z, a, DEV, ckpt, "sig")


# ------------------------------------------------------------------ WaveFill-Net
def test_imputer_resume(tmp_path, monkeypatch):
    """An imputer run stopped after epoch 1 of 2 continues and finishes."""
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
            "val": (torch.rand(4, 1024, C.SPEC.input_dim, generator=g), torch.zeros(4).long())}
    args = SimpleNamespace(method="mlp", tag="", epochs=2, loss="feat", force=False)
    with monkeypatch.context() as m:
        interrupt_after_first_save(m)
        with pytest.raises(Interrupted):
            WT.train_one(args, 0, data, DEV)
    rd = tmp_path / "ptv2" / "imputers" / "mlp" / "seed0"
    assert (rd / "last.pt").exists()
    _, st = WT.train_one(args, 0, data, DEV)
    assert st["completed"] and not (rd / "last.pt").exists()
    assert [h["epoch"] for h in __import__("json").loads((rd / "history.json").read_text())] == [0, 1]
