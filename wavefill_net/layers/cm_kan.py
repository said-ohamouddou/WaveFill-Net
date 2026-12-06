import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _legendre_table(num_grids: int, rank: int) -> torch.Tensor:
    """Legendre polynomials P_1..P_rank sampled on `num_grids` points of [-1, 1]."""
    t = torch.linspace(-1., 1., num_grids)
    polys = [torch.ones_like(t), t]
    for n in range(1, rank):
        polys.append(((2 * n + 1) * t * polys[n] - n * polys[n - 1]) / (n + 1))
    return torch.stack(polys[1:rank + 1], dim=-1)  # (G, R)


def set_context(x: torch.Tensor) -> torch.Tensor:
    """(B, N, d) -> (B, 2d): mean and max over the N points of each set (tree)."""
    return torch.cat([x.mean(1), x.amax(1)], dim=-1)


class CMKANLayer(nn.Module):
    """Context-Modulated KAN layer on point sets x (B, N, d) with a condition cond (B,).
    Each point's edge functions are modulated by its own set's pooled context:

        c        = LN([mean_n LN(x), max_n LN(x)])            set context (B, 2d)
        h        = W_c c                                      context code (B, k)
        x'_i     = (gamma_{w,i} + G_i h) * LN(x)_i + (beta_{w,i} + H_i h)
        psi_{i,r}= sum_g S_{i,g,r} b_g(x'_i)                  shared shapes
        y_o      = sum_{i,r} (A^w_{o,i,r} + sum_q s_q(h) U_{q,ir} V_{q,o}) psi_{i,r}
                   + base(SiLU(x))

    The context heads (G, H, s) start at zero, so the layer starts as a plain
    condition-only KAN; context_grid / context_mix switch the two modulations off.
    """

    def __init__(
            self,
            input_dim: int,
            output_dim: int,
            num_conditions: int,
            grid_min: float = -2.,
            grid_max: float = 2.,
            num_grids: int = 8,
            rank: int = 4,
            ctx_dim: int = 16,
            mix_rank: int = 4,
            context_grid: bool = True,
            context_mix: bool = True,
            use_base_update: bool = True,
            base_activation=nn.SiLU,
            spline_weight_init_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim, self.output_dim = input_dim, output_dim
        self.num_grids, self.rank, self.mix_rank = num_grids, rank, mix_rank
        self.context_grid, self.context_mix = context_grid, context_mix
        self.init_scale = spline_weight_init_scale

        # per-condition grid placement and mixing
        self.gamma = nn.Parameter(torch.ones(num_conditions, input_dim))
        self.beta = nn.Parameter(torch.zeros(num_conditions, input_dim))
        self.register_buffer("grid", torch.linspace(grid_min, grid_max, num_grids))
        self.width = (grid_max - grid_min) / (num_grids - 1)
        self.shapes = nn.Parameter(torch.empty(input_dim, num_grids, rank))
        self.mix = nn.Parameter(torch.empty(num_conditions, input_dim * rank, output_dim))

        # set-context modulation
        if context_grid or context_mix:
            self.ctx = nn.Linear(2 * input_dim, ctx_dim)
        if context_grid:
            self.ctx_grid = nn.Linear(ctx_dim, 2 * input_dim)           # -> (d gamma, d beta)
        if context_mix:
            self.ctx_scale = nn.Linear(ctx_dim, mix_rank)                # s(h)
            self.mix_u = nn.Parameter(torch.empty(mix_rank, input_dim * rank))
            self.mix_v = nn.Parameter(torch.empty(mix_rank, output_dim))

        self.use_base_update = use_base_update
        if use_base_update:
            self.base_activation = base_activation()
            self.base_linear = nn.Linear(input_dim, output_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            table = _legendre_table(self.num_grids, self.rank)
            self.shapes.copy_(table.expand(self.input_dim, -1, -1))
            self.shapes.add_(0.1 * torch.randn_like(self.shapes))
            w0 = torch.empty(self.input_dim * self.rank, self.output_dim)
            nn.init.trunc_normal_(w0, mean=0., std=self.init_scale / math.sqrt(self.rank))
            self.mix.copy_(w0.expand_as(self.mix))
            if self.context_grid:
                nn.init.zeros_(self.ctx_grid.weight)
                nn.init.zeros_(self.ctx_grid.bias)
            if self.context_mix:
                nn.init.zeros_(self.ctx_scale.weight)
                nn.init.zeros_(self.ctx_scale.bias)
                nn.init.normal_(self.mix_u, std=1. / math.sqrt(self.input_dim * self.rank))
                nn.init.normal_(self.mix_v, std=self.init_scale)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        xn = F.layer_norm(x, (d,))
        gamma, beta = self.gamma[cond], self.beta[cond]                   # (B, d)
        if self.context_grid or self.context_mix:
            c = set_context(xn)
            h = self.ctx(F.layer_norm(c, (2 * d,)))                       # (B, k)
        if self.context_grid:
            dg, db = self.ctx_grid(h).chunk(2, dim=-1)
            gamma, beta = gamma + dg, beta + db
        u = xn * gamma[:, None] + beta[:, None]                           # (B, N, d)
        z = (u[..., None] - self.grid) / self.width
        psi = torch.einsum("bnig,igr->bnir", torch.exp(-z * z), self.shapes).reshape(B, N, -1)
        ret = torch.bmm(psi, self.mix[cond])                              # (B, N, m)
        if self.context_mix:
            s = self.ctx_scale(h)                                         # (B, q)
            ret = ret + ((psi @ self.mix_u.t()) * s[:, None]) @ self.mix_v
        if self.use_base_update:
            ret = ret + self.base_linear(self.base_activation(x))
        return ret
