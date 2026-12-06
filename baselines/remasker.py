#!/usr/bin/env python3
"""ReMasker (Du, Melis & Wang, 2024) as a missing-wavelength imputer, one row per point.

The model is ReMasker's MaskedAutoencoder (alps-lab/remasker, commit b2eca0e), copied
with two compatibility edits: no tkinter import, np.float -> np.float64. Largest preset,
its own loss, and its optimiser as plugin_mae.py actually runs it. Two adaptations:
a fixed step budget, and half of the training rows hide one wavelength
block so the encoder sees the test-time pattern.

Training is shared by all backbones and keeps a snapshot at every validation step. Per
backbone, the reported snapshot has the highest validation OA through that backbone's
frozen classifier (common.OA_SELECT, ties -> lower validation loss); the lowest-loss one
is tested too ("min_val_loss" in the result file).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

import common as C

from timm.models.vision_transformer import Block  # noqa: E402  (as in ReMasker)

COLS: list[int] = []             # set in main(): xyz + spectral channels
CFG = dict(embed_dim=64, depth=8, decoder_depth=6, num_heads=4, mlp_ratio=4.0, mask_ratio=0.5)
EPS = 1e-6             # model_mae.py: masking threshold
LN_EPS = 1e-8          # plugin_mae.py / remasker_impute.py: LayerNorm eps
WEIGHT_DECAY = 0.01    # AdamW default: plugin_mae.py never passes its --weight_decay (0.05)
WARMUP_FRACTION = 40 / 600                     # 40 of ReMasker's 600 epochs


# ------------------------------------------------------------------ ReMasker (copied)
def get_1d_sincos_pos_embed(embed_dim, pos, cls_token=False):
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega
    out = np.einsum('m,d->md', np.arange(pos), omega)
    pos_embed = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


class MaskEmbed(nn.Module):
    def __init__(self, rec_len=25, embed_dim=64):
        super().__init__()
        self.rec_len = rec_len
        self.proj = nn.Conv1d(1, embed_dim, kernel_size=1, stride=1)

    def forward(self, x):
        return self.proj(x).transpose(1, 2)


class MaskedAutoencoder(nn.Module):
    def __init__(self, rec_len, embed_dim, depth, num_heads, decoder_embed_dim, decoder_depth,
                 decoder_num_heads, mlp_ratio, norm_layer=nn.LayerNorm):
        super().__init__()
        self.mask_embed = MaskEmbed(rec_len, embed_dim)
        self.rec_len = rec_len
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, rec_len + 1, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True,
                                           norm_layer=norm_layer) for _ in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, rec_len + 1, decoder_embed_dim),
                                              requires_grad=False)
        self.decoder_blocks = nn.ModuleList([Block(decoder_embed_dim, decoder_num_heads,
                                                   mlp_ratio, qkv_bias=True,
                                                   norm_layer=norm_layer)
                                             for _ in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, 1, bias=True)
        self.initialize_weights()

    def initialize_weights(self):
        pe = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], self.rec_len, cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))
        pe = get_1d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.rec_len, cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))
        w = self.mask_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def random_masking(self, x, m, mask_ratio):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio)) if self.training else int(torch.min(torch.sum(m, dim=1)))
        noise = torch.rand(N, L, device=x.device)
        noise[m < EPS] = 1
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        nask = torch.ones([N, L], device=x.device) - mask
        if self.training:
            mask[m < EPS] = 0
        return x_masked, mask, nask, ids_restore

    def forward_encoder(self, x, m, mask_ratio=0.5):
        x = self.mask_embed(x) + self.pos_embed[:, 1:, :]
        x, mask, nask, ids_restore = self.random_masking(x, m, mask_ratio)
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x), mask, nask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1) + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = torch.tanh(self.decoder_pred(self.decoder_norm(x))) / 2 + 0.5
        return x[:, 1:, :]

    def forward_loss(self, data, pred, mask, nask):
        target = data.squeeze(dim=1)
        loss = (pred.squeeze(dim=2) - target) ** 2
        return (loss * mask).sum() / mask.sum() + (loss * nask).sum() / nask.sum()

    def forward(self, data, miss_idx, mask_ratio=0.5):
        latent, mask, nask, ids_restore = self.forward_encoder(data, miss_idx, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        return self.forward_loss(data, pred, mask, nask), pred, mask, nask


def build_model():
    return MaskedAutoencoder(rec_len=len(COLS), embed_dim=CFG["embed_dim"], depth=CFG["depth"],
                             num_heads=CFG["num_heads"], decoder_embed_dim=CFG["embed_dim"],
                             decoder_depth=CFG["decoder_depth"],
                             decoder_num_heads=CFG["num_heads"], mlp_ratio=CFG["mlp_ratio"],
                             norm_layer=partial(nn.LayerNorm, eps=LN_EPS))


def make_optimizer(model, lr):
    """plugin_mae.py: AdamW(model.parameters(), lr, betas=(0.9, 0.95)), default decay."""
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                             weight_decay=WEIGHT_DECAY)


def warmup_steps(steps):
    return max(1, int(WARMUP_FRACTION * steps))


def lr_at(step, total, lr, min_lr, warmup):
    if step < warmup:
        return lr * step / warmup
    return min_lr + (lr - min_lr) * 0.5 * (1. + math.cos(math.pi * (step - warmup) / (total - warmup)))


# ------------------------------------------------------------------ train / fill
def block_mask(n, device, p_block=0.5):
    """1 = observed, 0 = missing. With probability p_block one wavelength block is missing."""
    m = torch.ones(n, len(COLS), device=device)
    rows = torch.rand(n, device=device) < p_block
    wl = torch.randint(0, 3, (n,), device=device)
    for w in range(3):
        sel = rows & (wl == w)
        if sel.any():
            m[sel.nonzero().squeeze(1)[:, None],
              torch.tensor(C.SPEC.wavelength_channels[w], device=device)] = 0
    return m


SETTINGS = "official-optim-v2"     # wd 0.01, LayerNorm eps 1e-8, warmup 1/15 (changes it)
DEFAULT_LR, DEFAULT_BATCH = 1e-3, 4096


def budget(args):
    """Everything a saved ReMasker depends on; anything made with another budget is not reused."""
    return {"steps": args.steps, "select": C.OA_SELECT, "lr": args.lr,
            "batch_size": args.batch_size, "settings": SETTINGS}


def default_budget():
    """Budget of the command-line defaults, required by make_tables."""
    return budget(SimpleNamespace(steps=C.REMASKER_STEPS, lr=DEFAULT_LR, batch_size=DEFAULT_BATCH))


@torch.no_grad()
def val_loss(model, val_rows, bs):
    """ReMasker's training loss on the validation rows, fixed masks (common.fixed_rng)."""
    model.train()                               # the training-time masking path
    tot, n = 0.0, 0
    with C.fixed_rng():
        for i in range(0, len(val_rows), bs):
            x = val_rows[i:i + bs]
            m = block_mask(len(x), x.device)
            with torch.autocast("cuda"):
                loss, _, _, _ = model((x * m).unsqueeze(1), m, mask_ratio=CFG["mask_ratio"])
            tot += float(loss) * len(x); n += len(x)
    return tot / n


def train(args, seed, rows, val_rows, device, rd):
    """Trains ReMasker or reuses a finished run; an interrupted run resumes exactly from
    rd/last.pt."""
    ckpt, resume = rd / "remasker.pt", rd / "last.pt"
    C.set_seed(seed)                                 # before the weights are initialised
    model = build_model().to(device)
    train_sig = C.signature(rows.numpy())
    if not args.force and (st := C.reuse_finished(
            ckpt, device, budget=budget(args), train_signature=train_sig)) is not None:
        model.load_state_dict(st["model_state"])
        print(f"[remasker seed{seed}] reusing {ckpt}")
        return model, st
    if args.force:
        resume.unlink(missing_ok=True)
    opt = make_optimizer(model, args.lr)
    scaler = torch.amp.GradScaler("cuda")
    data = rows.to(device)
    n, bs = len(data), args.batch_size
    warmup = warmup_steps(args.steps)
    print(f"[remasker seed{seed}] params {C.n_params(model):,}  rows {n:,}  steps {args.steps}",
          flush=True)
    model.train()
    vrows = val_rows.to(device)
    step, log, best, perm, pos, done_s = 0, [], C.BestTracker(), None, 0, 0.0
    snapshots = {}                                   # validation step -> weights (CPU)
    st = C.load_resume(resume, device, model=model, opt=opt, scaler=scaler)
    if st is not None:
        if st["budget"] != budget(args) or st["train_signature"] != train_sig:
            sys.exit(f"{resume} belongs to another run (steps / split); use --force")
        step, log, best = st["step"], st["log"], C.BestTracker(st["best"])
        snapshots = st["snapshots"]
        perm, pos, done_s = st["perm"], st["pos"], st["train_wall_s"]
        print(f"[remasker seed{seed}] resuming after step {step}", flush=True)
    t0 = time.time() - done_s
    while step < args.steps:
        if perm is None:                             # a new pass over the rows
            perm, pos = torch.randperm(n, device=device), 0
        for i in range(pos, n - bs + 1, bs):
            if step >= args.steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.steps, args.lr, 1e-5, warmup)
            x = data[perm[i:i + bs]]
            m = block_mask(len(x), device)
            with torch.autocast("cuda"):
                loss, _, _, _ = model((x * m).unsqueeze(1), m, mask_ratio=CFG["mask_ratio"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            step += 1
            if step % C.REMASKER_VAL_EVERY == 0 or step == args.steps:
                v = val_loss(model, vrows, bs)
                is_best = best.update(v, step, model)
                snapshots[step] = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                model.train()
                log.append({"step": step, "loss": loss.item(), "val_loss": v})
                print(f"[remasker seed{seed}] step {step}/{args.steps} loss {loss.item():.5f} "
                      f"val loss {v:.5f}{' *' if is_best else ''} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
                if step < args.steps:
                    C.save_resume(resume, model=model, opt=opt, scaler=scaler, step=step,
                                  perm=perm, pos=i + bs, best=best.state(), log=log,
                                  snapshots=snapshots,
                                  budget=budget(args), train_signature=train_sig,
                                  train_wall_s=time.time() - t0)
        perm = None
    last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    st = {"model_state": best.weights, "last_state": last_state, "best_step": best.step,
          "best_val_loss": best.score, "budget": budget(args), "steps": args.steps,
          "completed": True, "train_signature": train_sig, "cfg": CFG, "lr": args.lr,
          "batch_size": bs, "history": log, "snapshots": snapshots,
          "train_wall_s": time.time() - t0}
    model.load_state_dict(best.weights)
    print(f"[remasker seed{seed}] kept step {best.step} (lowest val loss {best.score:.5f})",
          flush=True)
    torch.save(st, ckpt)
    (rd / "history.json").write_text(json.dumps(log, indent=1))
    resume.unlink(missing_ok=True)
    return model, st


def fill_fn(model, wl, lo, hi):
    """fill_batch for common.fill_and_classify; wl's channels are masked so they never
    enter the encoder."""
    miss = C.SPEC.wavelength_channels[wl]

    def fill_batch(pc, _):
        B, N, _ = pc.shape
        r = ((pc[..., COLS] - lo) / (hi - lo + 1e-8)).reshape(B * N, -1)
        m = torch.ones_like(r)
        m[:, miss] = 0
        _, pred, _, _ = model((r * m).unsqueeze(1), m)
        pred = pred.squeeze(-1) * (hi - lo + 1e-8) + lo
        return pred.reshape(B, N, -1)[..., miss]
    return fill_batch


def select_by_oa(st, clf, Xva, yva, lo, hi, device) -> dict:
    """The snapshot with the highest validation OA through clf (averaged over the 3 missing
    wavelengths); a tie goes to the lower validation loss, then to the earlier step."""
    loss = {h["step"]: h["val_loss"] for h in st["history"]}
    model = build_model().to(device).eval()
    best, oa_by_step = C.BestTracker(maximize=True), {}
    y = yva.numpy()
    for step in sorted(st["snapshots"]):
        model.load_state_dict(st["snapshots"][step])
        oa_by_step[step] = float(np.mean([(C.fill_and_classify(
            clf, Xva, wl, fill_fn(model, wl, lo, hi), device) == y).mean() for wl in range(3)]))
        best.update(oa_by_step[step], step, model, tie=loss[step])
    return {"step": best.step, "val_oa": best.score, "val_loss": best.tie,
            "weights": best.weights, "val_oa_by_step": oa_by_step}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(p)
    p.add_argument("--steps", type=int, default=C.REMASKER_STEPS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    args = p.parse_args()
    C.init(args.dataset, args.backbone)
    COLS[:] = C.SPEC.imputer_cols
    assert COLS == list(range(len(COLS)))
    device = torch.device("cuda")
    name = C.run_name("remasker", args.tag)
    for s in C.parse_seeds(args.seeds):
        if not args.force and C.have_eval(name, s, budget(args)):
            continue
        data = C.load_split(s)
        rows = data["train"][0][..., COLS].reshape(-1, len(COLS))
        lo, hi = rows.min(0).values, rows.max(0).values        # min-max on training rows
        rows = (rows - lo) / (hi - lo + 1e-8)
        val_rows = (data["val"][0][..., COLS].reshape(-1, len(COLS)) - lo) / (hi - lo + 1e-8)
        lo_d, hi_d = lo.to(device), hi.to(device)
        rd = C.RUNS / "imputers" / name / f"seed{s}"
        rd.mkdir(parents=True, exist_ok=True)
        model, st = train(args, s, rows, val_rows, device, rd)
        clf = C.load_frozen_classifier(s, device)
        sel = select_by_oa(st, clf, data["val"][0], data["val"][1], lo_d, hi_d, device)
        print(f"[remasker seed{s}] {C.BACKBONE}: kept step {sel['step']} (val OA "
              f"{100 * sel['val_oa']:.1f}); lowest val loss: step {st['best_step']}", flush=True)
        Xte, yte = data["test"]
        y = yte.numpy()
        other = build_model().to(device).eval()

        def test(weights):
            other.load_state_dict(weights)
            return {wl: C.eval_fill(clf, Xte, y, wl, fill_fn(other, wl, lo_d, hi_d), device)
                    for wl in range(3)}
        per_wl = test(sel["weights"])
        loss_wl = {str(w): v for w, v in test(st["model_state"]).items()}
        last_oa = [100 * v["overall_accuracy"] for v in test(st["last_state"]).values()]
        C.write_eval(name, s, "imputer", per_wl, data, budget=budget(args),
                     params=C.n_params(model),
                     params_note="imputer only; frozen classifier not counted",
                     extra={"selection": {"rule": C.OA_SELECT, "score": "val_oa", "tie": "val_loss",
                                          "step": sel["step"], "val_oa": sel["val_oa"],
                                          "val_loss": sel["val_loss"],
                                          "val_oa_by_step": {str(k): v for k, v in sel["val_oa_by_step"].items()}},
                            "min_val_loss": {"rule": C.SELECT, "step": st["best_step"],
                                             "val_loss": st["best_val_loss"], "per_wl": loss_wl},
                            "last_epoch_oa": {"per_wl": last_oa, "avg": float(np.mean(last_oa))},
                            "train_wall_s": st.get("train_wall_s")})
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
