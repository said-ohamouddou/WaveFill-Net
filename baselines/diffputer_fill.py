#!/usr/bin/env python3
"""DiffPuter (Zhang et al., 2025) fill of the test set, one row per point, with the
official components (third_party/DiffPuter).

The training rows are complete, so the EM loop reduces to one M-step and one E-step.
Budgets are reduced for 1.03M training / 5.4M test rows (--max-steps, --sampling).
Checkpoint: lowest validation EDM loss (common.SELECT) on fixed noise. The chunk size
sets which random numbers each test row gets, so it is part of the fill's params.
Evaluate with: python -m baselines.classical_fill --dataset <dataset> --eval diffputer
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

import common as C
import fill_cache as FC

sys.path.insert(0, str(C.REPO / "baselines" / "third_party" / "DiffPuter"))
from diffusion_utils import SIGMA_MAX, SIGMA_MIN, rho, sample_step  # noqa: E402
from model import MLPDiffusion, Model                               # noqa: E402

COLS: list[int] = []             # set in main(): xyz + spectral
PROTOCOL = "v3"                  # bump when the training or scaling protocol changes
DEFAULT_SAMPLING, DEFAULT_HID, DEFAULT_CHUNK = "1x20", 1024, 131072


def params(a) -> dict:
    """Fill settings: part of the cache key and of the result file, checked by make_tables."""
    return {"sampling": a.sampling, "max_steps": a.max_steps, "dim_t": a.hid,
            "chunk": a.chunk, "select": C.SELECT, "protocol": PROTOCOL}


def default_params() -> dict:
    from types import SimpleNamespace
    return params(SimpleNamespace(sampling=DEFAULT_SAMPLING, max_steps=C.DIFFPUTER_STEPS,
                                  hid=DEFAULT_HID, chunk=DEFAULT_CHUNK))


def scaling(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and population std of the training rows (DiffPuter's mean_std, complete rows)."""
    mean, std = rows.mean(0), rows.std(0)
    if (std == 0).any():
        sys.exit(f"constant column(s) {np.flatnonzero(std == 0).tolist()} in the training "
                 "rows: DiffPuter's scaling would divide by zero")
    return mean, std


@torch.no_grad()
def impute_mask(net, x, mask, num_steps=50, N=20):
    """diffusion_utils.impute_mask with N as an argument (mask = 1 where missing). Same
    computation, without the random draws the original makes but never uses, so the
    fills match in distribution but not value for value."""
    dev = x.device
    steps = torch.arange(num_steps, dtype=torch.float32, device=dev)
    smin, smax = max(SIGMA_MIN, net.sigma_min), min(SIGMA_MAX, net.sigma_max)
    t = (smax ** (1 / rho) + steps / (num_steps - 1) * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
    t = torch.cat([net.round_sigma(t), torch.zeros_like(t[:1])])
    x_t = torch.randn_like(x) * t[0]
    for i, (tc, tn) in enumerate(zip(t[:-1], t[1:])):
        reps = N if i < num_steps - 1 else 1
        for j in range(reps):
            known = x + torch.randn_like(x) * tn
            unknown = sample_step(net, num_steps, i, tc, tn, x_t)
            x_prev = known * (1 - mask) + unknown * mask
            x_t = x_prev if j == reps - 1 else x_prev + torch.randn_like(x) * (tc ** 2 - tn ** 2).sqrt()
    return x_t


@torch.no_grad()
def val_loss(model, zv, bs=4096):
    """EDM loss on the validation rows with fixed noise (common.fixed_rng)."""
    model.eval()
    tot, n = 0.0, 0
    with C.fixed_rng():
        for i in range(0, len(zv), bs):
            b = zv[i:i + bs]
            tot += float(model(b)) * len(b); n += len(b)
    return tot / n


def resume_path(ckpt):
    """The mid-run checkpoint of the M-step whose final checkpoint is ckpt."""
    return ckpt.with_name(ckpt.stem + "_last.pt")


def m_step(z, zv, a, dev, ckpt, train_sig):
    """Trains DiffPuter on z, keeping the checkpoint with the lowest validation loss on zv.
    A saved model is reused only if trained the same way; interrupted runs resume exactly."""
    model = Model(denoise_fn=MLPDiffusion(len(COLS), a.hid), hid_dim=len(COLS)).to(dev)
    run = {"train_signature": train_sig, "protocol": PROTOCOL, "max_steps": a.max_steps,
           "hid": a.hid, "select": C.SELECT}
    if ckpt.exists():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        diff = [k for k, v in run.items() if st.get(k) != v]
        if diff:
            sys.exit(f"{ckpt} was trained another way ({', '.join(diff)}); delete it")
        model.load_state_dict(st["model_state"])
        print(f"reusing {ckpt}", flush=True)
        return model.denoise_fn_D.eval(), model, st
    resume = resume_path(ckpt)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.9, patience=50)
    data, vdata = torch.from_numpy(z).to(dev), torch.from_numpy(zv).to(dev)
    bs, n = 4096, len(z)
    per_epoch = math.ceil(n / bs)
    epochs = math.ceil(a.max_steps / per_epoch)
    print(f"M-step: {n:,} rows, {epochs} epochs x {per_epoch} steps", flush=True)
    start, best, log, done_s = 0, C.BestTracker(), [], 0.0
    st = C.load_resume(resume, dev, model=model, opt=opt, sched=sched)
    if st is not None:
        diff = [k for k, v in run.items() if st.get(k) != v]
        if diff:
            sys.exit(f"{resume} belongs to another run ({', '.join(diff)}); delete it")
        start, best, log, done_s = st["epoch"] + 1, C.BestTracker(st["best"]), st["log"], \
            st["train_wall_s"]
        print(f"resuming after epoch {start}", flush=True)
    t0 = time.time() - done_s
    for ep in range(start, epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        tot = torch.zeros((), dtype=torch.float64, device=dev)       # summed on the GPU
        steps = min(per_epoch, a.max_steps - ep * per_epoch)         # the last epoch stops at max_steps
        for i in range(0, steps * bs, bs):
            batch = data[perm[i:i + bs]]
            loss = model(batch)
            opt.zero_grad(); loss.backward(); opt.step()
            tot = tot + loss.detach().double() * len(batch)
        cur = tot.item() / min(n, steps * bs)                        # one sync per epoch
        sched.step(cur)
        if (ep + 1) % C.DIFFPUTER_VAL_EVERY == 0 or ep == epochs - 1:
            v = val_loss(model, vdata)
            is_best = best.update(v, ep, model)
            log.append({"epoch": ep, "loss": cur, "val_loss": v})
            print(f"  epoch {ep + 1}/{epochs} loss {cur:.4f} val loss {v:.4f}"
                  f"{' *' if is_best else ''} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if ep < epochs - 1:
                C.save_resume(resume, model=model, opt=opt, sched=sched, epoch=ep,
                              best=best.state(), log=log, train_wall_s=time.time() - t0,
                              **run)
    st = {"model_state": best.weights, "last_state": model.state_dict(),
          "best_epoch": best.step, "best_step": min((best.step + 1) * per_epoch, a.max_steps),
          "best_val_loss": best.score, "history": log, "train_wall_s": time.time() - t0,
          **run}
    tmp = ckpt.with_suffix(".partial")
    torch.save(st, tmp)
    tmp.rename(ckpt)
    resume.unlink(missing_ok=True)
    model.load_state_dict(best.weights)
    print(f"kept epoch {best.step + 1} (lowest val loss {best.score:.4f})", flush=True)
    return model.denoise_fn_D.eval(), model, st


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_dataset_arg(ap)
    ap.add_argument("--sampling", default=DEFAULT_SAMPLING, help="TRIALSxN (paper 20x20)")
    ap.add_argument("--max-steps", type=int, default=C.DIFFPUTER_STEPS)
    ap.add_argument("--hid", type=int, default=DEFAULT_HID)
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK, help="rows per sampling chunk")
    ap.add_argument("--debug-n-test", type=int, default=0,
                    help="smoke test on the first N test trees (writes diffputer_debug*, no eval)")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    C.init(a.dataset, a.backbone)
    COLS[:] = C.SPEC.imputer_cols
    for s in C.parse_seeds(a.seeds):
        fill_seed(a, s)


def fill_seed(a, seed):
    name = "diffputer" + (f"_debug{a.debug_n_test}" if a.debug_n_test else "")
    OUT, WORK = C.RUNS / "filled" / name, C.RUNS / "imputers" / name / f"seed{seed}"
    dev = torch.device("cuda")
    C.set_seed(seed)
    data = C.load_split(seed)
    Xtr, Xte = data["train"][0].numpy(), data["test"][0].numpy()
    if a.debug_n_test:
        Xte = Xte[:a.debug_n_test]
    key = {"test_signature": C.signature(Xte), "train_signature": C.signature(Xtr), **params(a)}
    if FC.finished(OUT / f"seed{seed}.npz", key):
        print(f"seed {seed}: fill exists, skipping", flush=True)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    rows = Xtr[..., COLS].reshape(-1, len(COLS))
    mean, std = scaling(rows)
    vrows = data["val"][0].numpy()[..., COLS].reshape(-1, len(COLS))
    net, full, mst = m_step(((rows - mean) / std / 2).astype(np.float32),
                            ((vrows - mean) / std / 2).astype(np.float32), a, dev,
                            WORK / f"model_{a.max_steps}steps_{C.SELECT}.pt", C.signature(Xtr))
    trials, N = map(int, a.sampling.lower().split("x"))
    cache = WORK / f"filled_{a.sampling}_partial.npz"
    have, ms = FC.load_partial(cache, key)
    z = torch.from_numpy(((Xte[..., COLS].reshape(-1, len(COLS)) - mean) / std / 2).astype(np.float32))
    for wl in range(3):
        if f"wl{wl}" in have:
            print(f"wl {wl}: cached", flush=True)
            continue
        miss = C.SPEC.wavelength_channels[wl]
        mask = torch.zeros_like(z); mask[:, miss] = 1
        z_obs = z * (1 - mask)
        acc = torch.zeros_like(z)
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(trials):
            for i in range(0, len(z), a.chunk):
                acc[i:i + a.chunk] += impute_mask(net, z_obs[i:i + a.chunk].to(dev),
                                                  mask[i:i + a.chunk].to(dev), N=N).cpu()
        torch.cuda.synchronize()
        ms[str(wl)] = 1000 * (time.time() - t0) / len(Xte)
        filled = (acc / trials)[:, miss].numpy() * 2 * std[miss] + mean[miss]
        have[f"wl{wl}"] = filled.reshape(len(Xte), Xte.shape[1], len(miss)).astype(np.float32)
        FC.save_partial(cache, key, have, ms)
        print(f"wl {wl}: {ms[str(wl)]:.0f} ms/tree", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"seed{seed}.npz", **have)
    (OUT / f"seed{seed}.json").write_text(json.dumps({
        "method": "diffputer", "seed": seed, "key": key, "fill_ms_per_tree": ms,
        "test_signature": C.test_signature(data), "train_signature": C.signature(Xtr),
        "n_params": C.n_params(full), "device": "cuda",
        "params": params(a),
        "selection": {"rule": C.SELECT, "score": "val_loss", "epoch": mst["best_epoch"] + 1,
                      "step": mst["best_step"], "value": mst["best_val_loss"]},
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    print(f"seed {seed} done; next: python -m baselines.classical_fill --dataset {C.SPEC.name} --eval {name}")


if __name__ == "__main__":
    main()
