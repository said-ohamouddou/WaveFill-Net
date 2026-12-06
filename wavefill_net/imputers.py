"""WaveFill-Net imputers: MLP, ReLU-KAN, FastKAN and the context-modulated CM-KAN /
CM-ReLU-KAN.

Per point: xyz + visible channels + a 16-d missing-wavelength embedding -> the missing
channels, sigmoid in [0, 1] (HeliALS 3 + 8 + 16 -> 4, Titan 3 + 2 + 16 -> 1). The MLP has
hidden width 256; every other imputer uses the width whose parameter count is closest to
it, so differences come from the layer rather than capacity.
"""
from __future__ import annotations

import torch
import torch.nn as nn

import common as C
from wavefill_net.layers.cm_kan import CMKANLayer
from wavefill_net.layers.cm_relu_kan import CMReLUKANLayer
from wavefill_net.layers.fast_kan import FastKANLayer
from wavefill_net.layers.relu_kan import ReLUKANLayer

EMB_DIM, MLP_HIDDEN, KAN_GRID, KAN_K, FAST_GRIDS, CM_RANK = 16, 256, 5, 3, 8, 4


class _Base(nn.Module):
    def __init__(self, hidden, n_vis, n_out):
        super().__init__()
        self.wl_embed = nn.Embedding(3, EMB_DIM)
        self.hidden_width, self.in_dim, self.n_out = hidden, 3 + n_vis + EMB_DIM, n_out

    def inputs(self, xyz, visible, wl_id):
        emb = self.wl_embed(wl_id).unsqueeze(1).expand(-1, xyz.shape[1], -1)
        return torch.cat([xyz, visible, emb], dim=-1)


class MLPImputer(_Base):
    def __init__(self, hidden, n_vis, n_out):
        super().__init__(hidden, n_vis, n_out)
        self.net = nn.Sequential(nn.Linear(self.in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, xyz, visible, wl_id):
        return torch.sigmoid(self.net(self.inputs(xyz, visible, wl_id)))


class ReLUKANImputer(_Base):
    def __init__(self, hidden, n_vis, n_out):
        super().__init__(hidden, n_vis, n_out)
        dims = [self.in_dim, hidden, hidden, hidden, n_out]
        self.layers = nn.ModuleList([ReLUKANLayer(i, KAN_GRID, KAN_K, o)
                                     for i, o in zip(dims[:-1], dims[1:])])

    def forward(self, xyz, visible, wl_id):
        B, N, _ = xyz.shape
        h = self.inputs(xyz, visible, wl_id).reshape(B * N, -1, 1)
        for layer in self.layers:
            h = layer(h)
        return torch.sigmoid(h.reshape(B, N, -1))


class FastKANImputer(_Base):
    def __init__(self, hidden, n_vis, n_out):
        super().__init__(hidden, n_vis, n_out)
        dims = [self.in_dim, hidden, hidden, hidden, n_out]
        self.layers = nn.ModuleList([FastKANLayer(i, o, num_grids=FAST_GRIDS)
                                     for i, o in zip(dims[:-1], dims[1:])])

    def forward(self, xyz, visible, wl_id):
        B, N, _ = xyz.shape
        h = self.inputs(xyz, visible, wl_id).reshape(B * N, -1)
        for layer in self.layers:
            h = layer(h)
        return torch.sigmoid(h.reshape(B, N, -1))


class CMKANImputer(_Base):
    """CM-KAN: each point's edge functions are modulated by the tree's pooled context
    (mean + max). The missing wavelength enters only through the input embedding; the
    layer parameters are shared by all wavelengths (num_conditions = 1)."""

    context = True                               # tree context (False: context ablation)

    def __init__(self, hidden, n_vis, n_out):
        super().__init__(hidden, n_vis, n_out)
        dims = [self.in_dim, hidden, hidden, hidden, n_out]
        self.layers = nn.ModuleList([CMKANLayer(i, o, num_conditions=1,
                                                num_grids=FAST_GRIDS, rank=CM_RANK,
                                                context_grid=self.context,
                                                context_mix=self.context)
                                     for i, o in zip(dims[:-1], dims[1:])])

    def forward(self, xyz, visible, wl_id):
        h = self.inputs(xyz, visible, wl_id)
        cond = torch.zeros_like(wl_id)           # single shared condition
        for layer in self.layers:
            h = layer(h, cond)
        return torch.sigmoid(h)


class CMKANNoContextImputer(CMKANImputer):
    """Context ablation: CM-KAN with the tree context switched off (no pooled context, no
    grid shift, no context mixing), at CM-KAN's width, so only the context differs."""
    context = False


class CMReLUKANImputer(CMKANImputer):
    """CM-ReLU-KAN: ReLU-KAN with the same tree-context modulation."""

    def __init__(self, hidden, n_vis, n_out):
        _Base.__init__(self, hidden, n_vis, n_out)
        dims = [self.in_dim, hidden, hidden, hidden, n_out]
        self.layers = nn.ModuleList([CMReLUKANLayer(i, KAN_GRID, KAN_K, o, num_conditions=1,
                                                    wl_grid=False)
                                     for i, o in zip(dims[:-1], dims[1:])])


KINDS = {"mlp": MLPImputer, "relukan": ReLUKANImputer, "fastkan": FastKANImputer,
         "cmkan": CMKANImputer, "cmrelukan": CMReLUKANImputer,
         "cmkan_noctx": CMKANNoContextImputer}
_WIDTH: dict = {}


def width(kind: str) -> int:
    key = (C.SPEC.name, kind)
    if key not in _WIDTH:
        n_vis, n_out = C.SPEC.n_visible, C.SPEC.ch_per_wl
        if kind == "mlp":
            _WIDTH[key] = MLP_HIDDEN
        elif kind == "cmkan_noctx":                     # context ablation: CM-KAN's width
            _WIDTH[key] = width("cmkan")
        else:
            target = C.n_params(MLPImputer(MLP_HIDDEN, n_vis, n_out))
            best, gap = 8, float("inf")
            for h in range(8, 1024):
                p = C.n_params(KINDS[kind](h, n_vis, n_out))
                if abs(p - target) < gap:
                    best, gap = h, abs(p - target)
                if p > target:
                    break
            _WIDTH[key] = best
    return _WIDTH[key]


def build(method: str) -> nn.Module:
    """method: a KINDS key."""
    return KINDS[method](width(method), C.SPEC.n_visible, C.SPEC.ch_per_wl)
