"""RMSE of the filled values (common.eval_fill) and its column in make_tables."""
import numpy as np
import pytest
import torch

import common as C
import make_tables as T


class FakeClassifier(torch.nn.Module):
    def forward(self, pc):
        return torch.zeros(len(pc), C.NUM_CLASSES, device=pc.device)


@pytest.mark.parametrize("ds", ["helials", "titan"])
def test_eval_fill_exact(ds):
    C.init(ds)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.rand(5, 64, C.SPEC.input_dim)
    y = np.zeros(5, dtype=int)
    for wl in range(3):
        ch = C.SPEC.wavelength_channels[wl]
        exact = C.eval_fill(FakeClassifier(), X, y, wl, lambda pc, i: pc[..., ch], dev)
        assert exact["rmse"] == 0
        off = C.eval_fill(FakeClassifier(), X, y, wl, lambda pc, i: pc[..., ch] + 0.1, dev)
        assert off["rmse"] == pytest.approx(0.1, rel=1e-4)
        assert len(off["rmse_per_channel"]) == C.SPEC.ch_per_wl
        assert off["rmse_per_channel"] == pytest.approx([0.1] * C.SPEC.ch_per_wl, rel=1e-4)
        assert off["overall_accuracy"] == 1.0          # the classification metrics stay


def test_tables_without_rmse():
    C.init("titan")
    r = {"per_wl": {str(w): {"overall_accuracy": 0.5, "macro_f1": 0.4} for w in range(3)},
         "params": None}
    assert T.seed_row(r)["rmse"] is None
    row = T.summarise("moddrop", "ModDrop", "Robust", {0: T.seed_row(r), 1: T.seed_row(r)}, None)
    assert row["rmse"] is None
    assert "| -- |" in T.md_line(row, {})


def test_tables_with_rmse():
    C.init("titan")
    rows = {s: T.seed_row({"per_wl": {str(w): {"overall_accuracy": 0.5, "macro_f1": 0.4,
                                               "rmse": 0.01 * (s + 1)} for w in range(3)},
                           "params": 10}) for s in range(2)}
    row = T.summarise("knn", "kNN", "Classical", rows, None)
    assert row["rmse"] == pytest.approx((0.015, np.std([0.01, 0.02], ddof=1)))
    assert "0.0150 ± 0.0071" in T.md_line(row, {})
