#!/usr/bin/env python3
"""Classifier-independent fills of the test set, classified by frozen classifier seed s.

--fill zero | mean | linear | knn | missforest   fit on the training points and fill
--eval NAME   classify RUNS/filled/NAME/seed<s>.npz (also for hyperimpute and diffputer)

A fill is seed<s>.npz with wl0..wl2 of shape (5261, 1024, channels of wl), plus
seed<s>.json with its timing, data signatures and params.

Usage:
    python -m baselines.classical_fill --dataset helials --fill knn
    python -m baselines.classical_fill --dataset helials --eval knn
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

import common as C
FAMILY = {"zero": "classical", "mean": "classical", "linear": "classical", "knn": "classical",
          "missforest": "classical", "hyperimpute": "classical", "diffputer": "imputer"}
MISSFOREST = dict(train_rows=200_000, n_trees=100, leaf=5, max_iter=10)
PARAMS = {"knn": {"k": 10}, "linear": {"max_train_points": 200_000},
          "missforest": {**MISSFOREST, "max_features": "sqrt", "start": "mean",
                         "stop": "first increase of the relative change", "version": 2}}


def missforest(flat_tr, Xte_flat, wl, seed, train_rows, n_trees, leaf, max_iter=10):
    """missForest (R package defaults) for wavelength wl on [training rows ; test rows].
    Returns (test imputation of wl's channels, seconds).

    Each missing channel's forest uses all other columns, including the other missing
    channels at their current imputation, and the run stops when the relative change
    first increases. Its observed rows are the complete training rows, identical in every
    iteration, so each forest is fitted once; this equals refitting with the same seed."""
    cols = C.SPEC.imputer_cols
    miss = [cols.index(c) for c in C.SPEC.wavelength_channels[wl]]
    tr = flat_tr[:, cols].astype(np.float64)
    if train_rows < len(tr):
        tr = tr[np.sort(np.random.default_rng(seed).choice(len(tr), train_rows, replace=False))]
    te = Xte_flat[:, cols].astype(np.float64)
    te[:, miss] = tr[:, miss].mean(0)
    forests = []
    for j in miss:
        pred = [c for c in range(len(cols)) if c != j]
        rf = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=leaf, max_features="sqrt",
                                   random_state=seed + j, n_jobs=-1).fit(tr[:, pred], tr[:, j])
        forests.append((j, pred, rf))
    print(f"  missForest wl {wl}: {len(miss)} forests fitted on {len(tr):,} rows", flush=True)
    tr_sq = float((tr ** 2).sum())
    t0 = time.perf_counter()
    conv_new, conv_old, it, old = 0.0, np.inf, 0, te[:, miss].copy()
    while conv_new < conv_old and it < max_iter:
        if it:
            conv_old = conv_new
        old = te[:, miss].copy()
        for j, pred, rf in forests:
            te[:, j] = rf.predict(te[:, pred])
        it += 1
        conv_new = float(((te[:, miss] - old) ** 2).sum() / (tr_sq + (te ** 2).sum()))
        print(f"  missForest wl {wl}: iteration {it}, relative change {conv_new:.3e}", flush=True)
    out = te[:, miss] if it == max_iter else old
    return out.astype(np.float32), time.perf_counter() - t0


def fit_predict(method, wl, flat_tr, Xte_flat, seed):
    vis, miss = C.SPEC.visible_missing(wl)
    cols, k = [0, 1, 2] + vis, len(miss)
    if method == "zero":
        return np.zeros((len(Xte_flat), k), np.float32), 0.0
    if method == "mean":
        mu = flat_tr[:, miss].mean(0)
        t0 = time.perf_counter()
        out = np.broadcast_to(mu, (len(Xte_flat), k)).astype(np.float32)
        return out, time.perf_counter() - t0
    if method == "missforest":
        return missforest(flat_tr, Xte_flat, wl, seed, **MISSFOREST)
    Xf, Yf = flat_tr[:, cols], flat_tr[:, miss]
    if method == "linear":
        sel = np.random.default_rng(seed).choice(len(Xf), 200_000, replace=False)
        reg = LinearRegression(n_jobs=-1).fit(Xf[sel], Yf[sel])
    elif method == "knn":
        reg = NearestNeighbors(n_neighbors=10, n_jobs=-1).fit(Xf)
    else:
        raise ValueError(method)
    Q = Xte_flat[:, cols]
    t0 = time.perf_counter()
    if method == "knn":
        out = np.empty((len(Q), k), np.float32)
        for i in range(0, len(Q), 500_000):
            _, nn_idx = reg.kneighbors(Q[i:i + 500_000])
            out[i:i + 500_000] = Yf[nn_idx].mean(1)
    else:
        out = reg.predict(Q).astype(np.float32).reshape(len(Q), k)
    return out, time.perf_counter() - t0


def fill_path(name, seed):
    return C.RUNS / "filled" / name / f"seed{seed}.npz"


def do_fill(method, data, seed):
    FILLED = fill_path(method, seed).parent
    FILLED.mkdir(parents=True, exist_ok=True)
    Xtr, Xte = data["train"][0].numpy(), data["test"][0].numpy()
    F = C.SPEC.input_dim
    flat_tr = Xtr.reshape(-1, F)
    n, npt = Xte.shape[:2]
    Xte_flat = Xte.reshape(-1, F)
    arrays, ms = {}, {}
    for wl in range(3):
        out, secs = fit_predict(method, wl, flat_tr, Xte_flat, seed)
        arrays[f"wl{wl}"] = out.reshape(n, npt, -1)
        ms[str(wl)] = 1000 * secs / n
        print(f"[{method} seed{seed}] wl {wl}: {ms[str(wl)]:.3f} ms/tree", flush=True)
    np.savez(fill_path(method, seed), **arrays)
    fill_path(method, seed).with_suffix(".json").write_text(json.dumps({
        "method": method, "seed": seed, "fill_ms_per_tree": ms,
        "test_signature": C.test_signature(data), "train_signature": C.signature(Xtr),
        "params": PARAMS.get(method, {}), "device": "cpu",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))


def do_eval(name, seeds, force):
    device = torch.device("cuda")
    for s in seeds:
        npz = fill_path(name, s)
        if not npz.exists():
            sys.exit(f"{npz} missing")
        meta = json.loads(npz.with_suffix(".json").read_text())
        budget = meta.get("params", {})
        if not force and C.have_eval(name, s, budget):
            continue
        data = C.load_split(s)
        if meta["test_signature"] != C.test_signature(data):
            sys.exit(f"{npz} was filled for another test set")
        if meta.get("train_signature") != C.signature(data["train"][0].numpy()):
            sys.exit(f"{npz} was fitted on another seed's training trees")
        filled = np.load(npz)
        Xte, yte = data["test"]
        clf = C.load_frozen_classifier(s, device)
        per_wl = {}
        for wl in range(3):
            values = torch.from_numpy(filled[f"wl{wl}"])
            per_wl[wl] = C.eval_fill(clf, Xte, yte.numpy(), wl,
                                     lambda pc, i: values[i:i + len(pc)].to(device), device)
        C.write_eval(name, s, FAMILY.get(name, "classical"), per_wl, data, budget=budget,
                     params=meta.get("n_params"),
                     params_note=f"fitted on seed {s}'s training trees",
                     extra={"fill_ms_per_tree": meta["fill_ms_per_tree"],
                            "fill_device": meta.get("device"),
                            "selection": meta.get("selection")})
        del clf
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_dataset_arg(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fill", choices=["zero", "mean", "linear", "knn", "missforest"])
    g.add_argument("--eval")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    C.init(args.dataset, args.backbone)
    seeds = C.parse_seeds(args.seeds)
    if args.fill:
        for s in seeds:
            if fill_path(args.fill, s).exists() and not args.force:
                print(f"[{args.fill} seed{s}] fill exists, skipping")
            else:
                do_fill(args.fill, C.load_split(s), s)
    else:
        do_eval(args.eval, seeds, args.force)


if __name__ == "__main__":
    main()
