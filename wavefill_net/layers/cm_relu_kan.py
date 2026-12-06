import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cm_kan import set_context


class CMReLUKANLayer(nn.Module):
    """ReLU-KAN (Qiu et al., 2024) with CM-KAN's set-context modulation, on point sets
    x (B, N, d) with a condition cond (B,):

        c   = LN([mean_n x, max_n x])                         set context (B, 2d)
        h   = W_c c                                           context code (B, k)
        u_i = (gamma_{w,i} + G_i h) x_i + (beta_{w,i} + H_i h)
        R_{i,j}(u_i) = [ r ReLU(u_i - s_{ij}) ReLU(e_{ij} - u_i) ]^2   ReLU-KAN basis,
                                                              trainable s, e
        y_o = sum_{i,j} (W_{o,ij} + sum_q s_q(h) U_{q,ij} V_{q,o}) R_{i,j} + b_o

    ReLU-KAN's Conv2d over the basis map is implemented as the equivalent dense layer.
    gamma / beta start at 1 / 0 and the context heads at zero, so the layer starts as
    exactly ReLU-KAN; wl_grid / context_grid / context_mix switch the modulations.
    """

    def __init__(self, input_dim: int, g: int, k: int, output_dim: int,
                 num_conditions: int, ctx_dim: int = 16, mix_rank: int = 4,
                 wl_grid: bool = True, context_grid: bool = True,
                 context_mix: bool = True, train_ab: bool = True) -> None:
        super().__init__()
        self.input_dim, self.output_dim = input_dim, output_dim
        self.g, self.k, self.nb = g, k, g + k
        self.r = 4 * g * g / ((k + 1) * (k + 1))
        self.wl_grid, self.context_grid, self.context_mix = wl_grid, context_grid, context_mix

        low = torch.arange(-k, g, dtype=torch.float32) / g
        self.phase_low = nn.Parameter(low.repeat(input_dim, 1), requires_grad=train_ab)
        self.phase_high = nn.Parameter((low + (k + 1) / g).repeat(input_dim, 1),
                                       requires_grad=train_ab)
        self.linear = nn.Linear(input_dim * self.nb, output_dim)       # ReLU-KAN's Conv2d

        n_grid = num_conditions if wl_grid else 1
        self.gamma = nn.Parameter(torch.ones(n_grid, input_dim))
        self.beta = nn.Parameter(torch.zeros(n_grid, input_dim))
        if context_grid or context_mix:
            self.ctx = nn.Linear(2 * input_dim, ctx_dim)
        if context_grid:
            self.ctx_grid = nn.Linear(ctx_dim, 2 * input_dim)
            nn.init.zeros_(self.ctx_grid.weight)
            nn.init.zeros_(self.ctx_grid.bias)
        if context_mix:
            self.ctx_scale = nn.Linear(ctx_dim, mix_rank)
            nn.init.zeros_(self.ctx_scale.weight)
            nn.init.zeros_(self.ctx_scale.bias)
            self.mix_u = nn.Parameter(torch.randn(mix_rank, input_dim * self.nb)
                                      / math.sqrt(input_dim * self.nb))
            self.mix_v = nn.Parameter(0.1 * torch.randn(mix_rank, output_dim))

    def basis(self, u: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., d * (g+k)) ReLU-KAN basis, flattened row-major (i, j)."""
        u = u[..., None]
        b = torch.relu(u - self.phase_low) * torch.relu(self.phase_high - u) * self.r
        return (b * b).flatten(-2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        g_idx = cond if self.wl_grid else torch.zeros_like(cond)
        gamma, beta = self.gamma[g_idx], self.beta[g_idx]                # (B, d)
        if self.context_grid or self.context_mix:
            c = set_context(x)
            h = self.ctx(F.layer_norm(c, (2 * d,)))                       # (B, k)
        if self.context_grid:
            dg, db = self.ctx_grid(h).chunk(2, dim=-1)
            gamma, beta = gamma + dg, beta + db
        R = self.basis(x * gamma[:, None] + beta[:, None])                # (B, N, d*(g+k))
        ret = self.linear(R)
        if self.context_mix:
            s = self.ctx_scale(h)
            ret = ret + ((R @ self.mix_u.t()) * s[:, None]) @ self.mix_v
        return ret
