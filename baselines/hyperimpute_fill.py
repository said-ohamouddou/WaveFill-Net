#!/usr/bin/env python3
"""HyperImpute (Jarrett et al., 2022) fill of the test set, default configuration.

HyperImpute is transductive (transform() fits its column models on the matrix it is
given), so per missing wavelength it runs once on [200k complete training rows ; test
rows with that wavelength hidden]. The models only see observed values, and the time
per tree includes fitting.

Runs in the hyperimpute conda env (no point-cloud imports), then is evaluated in myenv:
    PYTHONNOUSERSITE=1 <hyperimpute env>/bin/python -s -m baselines.hyperimpute_fill --dataset helials
    python -m baselines.classical_fill --dataset helials --eval hyperimpute
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import datasets as D            # numpy + h5py only
import fill_cache as FC          # numpy + json only

REPO = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_ROWS = 200_000


def params(train_rows: int) -> dict:
    """Fill settings, checked by make_tables (which imports this module in the main env,
    hence the lazy hyperimpute import)."""
    return {"train_rows": train_rows, "config": "default", "transductive": True}


def default_params() -> dict:
    return params(DEFAULT_TRAIN_ROWS)


def fill_seed(a, spec, cache, seed, RUNS):
    from hyperimpute.plugins.imputers import Imputers
    COLS = spec.imputer_cols
    arr = D.load_arrays(spec, seed, cache)
    Xtr, Xte = arr["train"][0], arr["test"][0]
    if a.debug_n_test:
        Xte = Xte[:a.debug_n_test]
    sig, tr_sig = D.signature(Xte), D.signature(Xtr)
    rng = np.random.default_rng(seed)
    tr = Xtr[..., COLS].reshape(-1, len(COLS))
    tr = tr[rng.choice(len(tr), a.train_rows, replace=False)].astype(np.float64)
    n, npt = Xte.shape[:2]
    te = Xte[..., COLS].reshape(-1, len(COLS)).astype(np.float64)
    name = "hyperimpute" + (f"_debug{a.debug_n_test}" if a.debug_n_test else "")
    dst = RUNS / "filled" / name
    final = dst / f"seed{seed}.npz"
    key = {"test_signature": sig, "train_signature": tr_sig, "random_state": seed,
           **params(a.train_rows)}
    if FC.finished(final, key):
        print(f"seed {seed}: fill exists, skipping", flush=True)
        return
    dst.mkdir(parents=True, exist_ok=True)
    part = dst / f"seed{seed}_partial.npz"
    out, ms = FC.load_partial(part, key)
    for w in range(3):
        if f"wl{w}" in out:
            print(f"seed {seed} wl {w}: cached", flush=True)
            continue
        miss = spec.wavelength_channels[w]
        q = te.copy()
        q[:, miss] = np.nan
        M = pd.DataFrame(np.concatenate([tr, q]))
        imp = Imputers().get("hyperimpute", random_state=seed)
        t0 = time.time()
        print(f"seed {seed} wl {w}: HyperImpute on {len(tr):,} training + {len(q):,} test rows",
              flush=True)
        filled = np.asarray(imp.fit_transform(M))[len(tr):, miss]
        ms[str(w)] = 1000 * (time.time() - t0) / n
        out[f"wl{w}"] = filled.reshape(n, npt, len(miss)).astype(np.float32)
        FC.save_partial(part, key, out, ms)
        print(f"seed {seed} wl {w}: done in {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(final, **out)
    final.with_suffix(".json").write_text(json.dumps({
        "method": "hyperimpute", "seed": seed, "key": key, "fill_ms_per_tree": ms,
        "test_signature": sig,
        "train_signature": tr_sig,
        "params": params(a.train_rows),
        "device": "cpu", "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    part.unlink(); part.with_suffix(".json").unlink()
    print(f"wrote {final}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(D.DATASETS))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--train-rows", type=int, default=DEFAULT_TRAIN_ROWS)
    ap.add_argument("--debug-n-test", type=int, default=0)
    a = ap.parse_args()
    spec = D.DATASETS[a.dataset]
    RUNS = Path(os.environ.get("BENCH_RUNS", REPO / "runs")) / a.dataset
    cache = D.load_cache(spec)
    for s in [int(x) for x in a.seeds.split(",")]:
        fill_seed(a, spec, cache, s, RUNS)


if __name__ == "__main__":
    main()
