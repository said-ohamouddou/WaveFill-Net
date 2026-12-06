#!/usr/bin/env python3
"""Optech Titan -> 1024 x 7 per-tree point clouds, with the HeliALS pipeline: drop ground,
noise and building points; 5 cm voxels; cross-channel 1-NN fill, then per-tree median;
farthest-point sampling to 1024 points; xyz to the unit sphere.

Titan-specific choices:
  - The channels do not share footprints, so the 1-NN radius is 2.0 m instead of 0.20 m
    (with 1.0 m, 18 % of the sparse 532 nm values would fall back to the median).
  - Intensities are heavily skewed, so they are scaled with the 0.5 / 99.5 percentiles
    of the non-test trees (never the test trees), clipped to [0, 1].
  - The FPS seed of a tree is zlib.crc32(tree id), which is reproducible across runs.

    python -m data_prep.prepare_titan          # -> data/titan/npy/<tree>.npy
"""
from __future__ import annotations

import argparse
import glob
import zlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import laspy
import numpy as np
from scipy.spatial import cKDTree

import datasets as D

CHANNEL_IDS = (1, 2, 3)                      # LAS user_data -> 1550 / 1064 / 532 nm
FEATURES = ["x", "y", "z", "intensity_1550", "intensity_1064", "intensity_532", "return_number"]
NUM_POINTS = 1024

DROP_CLASSES = (2, 6, 7)


def voxel_aggregate(xyz, intensity, channel, ret, voxel):
    idx = np.floor((xyz - xyz.min(0)) / voxel).astype(np.int64)
    dims = idx.max(0) + 1
    keys = idx[:, 0] * dims[1] * dims[2] + idx[:, 1] * dims[2] + idx[:, 2]
    _, inv = np.unique(keys, return_inverse=True)
    M = inv.max() + 1
    cnt = np.bincount(inv, minlength=M).astype(np.float64)
    xyz_v = np.stack([np.bincount(inv, xyz[:, c], M) / cnt for c in range(3)], 1)
    ret_v = np.bincount(inv, ret, M) / cnt
    inten = np.full((M, 3), np.nan)
    for k, cid in enumerate(CHANNEL_IDS):
        m = channel == cid
        if m.any():
            num = np.bincount(inv[m], intensity[m], M)
            den = np.bincount(inv[m], minlength=M)
            with np.errstate(invalid="ignore", divide="ignore"):
                inten[:, k] = np.where(den > 0, num / den, np.nan)
    return xyz_v, inten, ret_v


def nn_fill(xyz, inten, radius):
    out, filled = inten.copy(), np.zeros(3, int)
    for k in range(3):
        has = np.isfinite(out[:, k])
        if has.all() or not has.any():
            continue
        d, j = cKDTree(xyz[has]).query(xyz[~has])
        ok = d <= radius
        miss = np.where(~has)[0]
        out[miss[ok], k] = out[has, k][j[ok]]
        filled[k] = int(ok.sum())
    return out, filled


def median_fill(inten):
    out, filled = inten.copy(), np.zeros(3, int)
    for k in range(3):
        bad = ~np.isfinite(out[:, k])
        if bad.any():
            filled[k] = int(bad.sum())
            out[bad, k] = np.median(out[~bad, k]) if (~bad).any() else 0.0
    return out, filled


def fps(xyz, n, rng):
    N = len(xyz)
    if N <= n:
        idx = np.concatenate([np.arange(N), rng.choice(N, n - N, replace=True)]) if N < n else np.arange(N)
        rng.shuffle(idx)
        return idx
    idx = np.zeros(n, np.int64)
    idx[0] = rng.integers(N)
    d = np.full(N, np.inf)
    for i in range(1, n):
        d = np.minimum(d, ((xyz - xyz[idx[i - 1]]) ** 2).sum(1))
        idx[i] = int(d.argmax())
    return idx


def process_tree(path, voxel, radius):
    las = laspy.read(path)
    cls = np.asarray(las.classification)
    keep = ~np.isin(cls, DROP_CLASSES)
    if keep.sum() < 1:
        return None
    xyz = np.vstack([las.x, las.y, las.z]).T[keep].astype(np.float64)
    xyz_v, inten, ret_v = voxel_aggregate(xyz, np.asarray(las.intensity, np.float64)[keep],
                                          np.asarray(las.user_data)[keep],
                                          np.asarray(las.return_number, np.float64)[keep], voxel)
    native = np.isfinite(inten).sum(0)
    inten, nn = nn_fill(xyz_v, inten, radius)
    inten, med = median_fill(inten)
    return {"xyz": xyz_v - xyz_v.mean(0), "inten": inten, "ret": ret_v,
            "n_raw": int(len(cls)), "n_kept": int(keep.sum()), "n_voxels": len(xyz_v),
            "native": native.tolist(), "nn": nn.tolist(), "median": med.tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(D.DATA / "titan" / "raw_las"))
    ap.add_argument("--output", default=str(D.DATASETS["titan"].npy_dir))
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--nn-radius", type=float, default=2.0)
    ap.add_argument("--points", type=int, default=NUM_POINTS)
    ap.add_argument("--clip-pct", type=float, default=0.5, help="robust bounds: [p, 100-p] percentiles")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)

    split = D.read_split()
    wanted = {r["segment"] for r in split}
    train = {r["segment"] for r in split if r["set"] == "pool"}   # non-test trees
    files = sorted(glob.glob(os.path.join(a.input, "*.las")))
    files = [f for f in files if os.path.basename(f)[:-4] in wanted]
    assert len(files) == len(wanted), f"{len(wanted) - len(files)} trees have no LAS file"
    print(f"{len(files)} LAS files -> {a.output}  (voxel {a.voxel} m, 1-NN radius {a.nn_radius} m)")

    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(process_tree, files, [a.voxel] * len(files), [a.nn_radius] * len(files),
                          chunksize=16))
    print(f"aggregated in {time.time() - t0:.0f} s")

    # global robust bounds of the three intensities on the non-test trees only (pass 1)
    tr = np.concatenate([r["inten"] for f, r in zip(files, res)
                         if r is not None and os.path.basename(f)[:-4] in train])
    lo, hi = np.percentile(tr, a.clip_pct, 0), np.percentile(tr, 100 - a.clip_pct, 0)
    print("train intensity bounds:", dict(zip(FEATURES[3:6], zip(lo.tolist(), hi.tolist()))))

    meta, cov = {}, {"native": np.zeros(3), "nn": np.zeros(3), "median": np.zeros(3), "voxels": 0}
    for f, r in zip(files, res):
        stem = os.path.basename(f)[:-4]
        if r is None:
            print(f"  skip {stem}: no points after cleaning")
            continue
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        idx = fps(r["xyz"], a.points, rng)
        xyz = r["xyz"][idx]
        xyz = xyz - xyz.mean(0)
        xyz = xyz / max(np.linalg.norm(xyz, axis=1).max(), 1e-12)
        inten = np.clip((r["inten"][idx] - lo) / np.maximum(hi - lo, 1e-12), 0, 1)
        out = np.hstack([xyz, inten, r["ret"][idx, None]]).astype(np.float32)
        np.save(os.path.join(a.output, f"{stem}.npy"), out)
        for k in ("native", "nn", "median"):
            cov[k] += r[k]
        cov["voxels"] += r["n_voxels"]
        meta[stem] = {k: r[k] for k in ("n_raw", "n_kept", "n_voxels", "native", "nn", "median")}
    V = cov["voxels"]
    summary = {
        "features": FEATURES, "voxel_m": a.voxel, "nn_radius_m": a.nn_radius,
        "dropped_classes": list(DROP_CLASSES), "split_csv": D.SPLIT_CSV.name,
        "bounds_from": f"{len(train)} non-test (pool) trees of the benchmark split", "fps_seed": "zlib.crc32(tree id)", "points": a.points, "trees": len(meta),
        "train_intensity_bounds": {"low_pct": a.clip_pct, "low": lo.tolist(), "high": hi.tolist()},
        "coverage_share_per_channel": {k: (cov[k] / V).round(4).tolist() for k in ("native", "nn", "median")},
        "trees_with_fewer_points_than_target": int(sum(m["n_voxels"] < a.points for m in meta.values())),
    }
    json.dump({"summary": summary, "per_tree": meta}, open(os.path.join(a.output, "metadata.json"), "w"), indent=1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
