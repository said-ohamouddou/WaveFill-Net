"""WaveFill-Net training: the batched validation loss equals the reference computation."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import common as C
from wavefill_net import imputers as W
from wavefill_net import train as T

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@torch.no_grad()
def reference_val_feat(clf, model, X, dev):
    """Reference computation: complete-tree features recomputed for each wavelength."""
    out = []
    for wl in range(3):
        pc = X.to(dev)
        xyz, vis, _ = T.split(pc, wl)
        v = model(xyz, vis, T.wl_ids(len(pc), wl, dev))
        ff = clf.backbone.forward_features(T.fill(pc, wl, v)).float()
        fc = clf.backbone.forward_features(pc).float()
        out.append((F.mse_loss(ff, fc) / (fc.var() + 1e-6)).item())
    return float(np.mean(out))


def test_complete_features_cached():
    C.init("helials")
    dev = torch.device("cuda")
    torch.manual_seed(0)
    clf = C.make_classifier().to(dev).eval()
    model = W.build("mlp").to(dev).eval()
    X = torch.rand(3, 1024, C.SPEC.input_dim)
    new = T.val_feat(clf, model, X, dev, T.complete_features(clf, X, dev))
    assert new == pytest.approx(reference_val_feat(clf, model, X, dev), rel=1e-6, abs=1e-6)


def test_default_budget_matches_main_results():
    """The default loss keeps the budget of the main-run result files (so they stay valid)."""
    from types import SimpleNamespace
    args = SimpleNamespace(epochs=100, loss=C.IMP_RECIPE["loss"])
    assert T.budget(args) == {"epochs": 100, "loss": "feat", "select": C.OA_SELECT}
    assert T.budget(SimpleNamespace(epochs=100, loss="recon"))["loss"] == "recon"


def test_imputer_loss_recon_and_feat():
    C.init("helials")
    dev = torch.device("cuda")
    torch.manual_seed(0)
    clf = C.make_classifier().to(dev).eval()
    pc = torch.rand(2, 1024, C.SPEC.input_dim, device=dev)
    wl = 1
    _, _, real = T.split(pc, wl)
    pred = torch.rand_like(real)
    assert T.imputer_loss("recon", clf, pc, wl, pred).item() == pytest.approx(
        F.mse_loss(pred, real).item())
    assert T.imputer_loss("feat", clf, pc, wl, pred).item() == pytest.approx(
        C.feat_loss(clf, T.fill(pc, wl, pred), pc).item())
