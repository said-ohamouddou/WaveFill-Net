"""Every backbone and imputer matches its reference fingerprint (tests/fingerprint.py)."""
from fingerprint import fingerprint

try:
    from wavefill_net import imputers as W
except ImportError:
    import imputers as W

KINDS = {"mlp", "relukan", "fastkan", "cmkan", "cmrelukan", "cmkan_noctx"}


def test_imputer_kinds():
    assert set(W.KINDS) == KINDS


def test_imputers_match_reference(ref_fingerprint):
    now = fingerprint()["imputers"]
    for key, ref in ref_fingerprint["imputers"].items():
        if key.endswith("/cmkan_wc"):
            continue
        assert now[key] == ref, key


def test_backbones_match_reference(ref_fingerprint):
    assert fingerprint()["backbones"] == ref_fingerprint["backbones"]


# ---------------------------------------------------------------- context ablation
import pytest
import torch

import common as C


def _fills_first_point(model):
    """Fill of point 0 for a tree, and for the same tree with every other point changed."""
    torch.manual_seed(0)
    xyz, vis = torch.rand(1, 32, 3), torch.rand(1, 32, C.SPEC.n_visible)
    wl = torch.zeros(1, dtype=torch.long)
    a = model(xyz, vis, wl)[:, 0]
    xyz[:, 1:], vis[:, 1:] = torch.rand(1, 31, 3), torch.rand(1, 31, C.SPEC.n_visible)
    return a, model(xyz, vis, wl)[:, 0]


@pytest.mark.parametrize("ds", ["helials", "titan"])
def test_cmkan_noctx_same_width_as_cmkan(ds):
    """The context ablation changes only the context: same width as CM-FastKAN."""
    C.init(ds, "ptv2")
    assert W.width("cmkan_noctx") == W.width("cmkan")


def test_cmkan_noctx_has_only_cmkan_parameters_without_context():
    C.init("helials", "ptv2")
    off, full = W.build("cmkan_noctx"), W.build("cmkan")
    names = {k for k, _ in off.named_parameters()}
    assert not any(t in k for k in names for t in ("ctx", "mix_u", "mix_v"))
    assert names < {k for k, _ in full.named_parameters()}


def test_cmkan_noctx_is_per_point():
    """Without the tree context, a point's fill does not depend on the other points."""
    C.init("helials", "ptv2")
    a, b = _fills_first_point(W.build("cmkan_noctx").eval())
    assert torch.allclose(a, b, atol=1e-6)


def test_cmkan_uses_context():
    """Control for the test above: CM-FastKAN does depend on the other points."""
    C.init("helials", "ptv2")
    m = W.build("cmkan").eval()
    for layer in m.layers:                   # context heads start at zero: make them active
        torch.nn.init.normal_(layer.ctx_grid.weight, std=0.5)
    a, b = _fills_first_point(m)
    assert not torch.allclose(a, b, atol=1e-6)
