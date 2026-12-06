#!/usr/bin/env python3
"""End-to-end time to classify one tree with a wavelength missing (fill + classifier),
for every method, on seed-0 models and an idle machine. Writes CLS_RUNS/timing.json.

CPU fills are refitted and only their imputation is timed. HyperImpute fits and fills in
one call, so its time is the one recorded during the run, fitting included (marked *).

    python timing.py --dataset helials
"""
from __future__ import annotations

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

import common as C
import train_classifiers as TC
from baselines import remasker as TR
from baselines import robust_classifiers as RC
from baselines import classical_fill as CF
from baselines import diffputer_fill as DPF
from baselines.classical_fill import fill_path
from wavefill_net import imputers as W
from wavefill_net import train as TI

CPU_FILLS = ["zero", "mean", "linear", "knn", "missforest"]


def cpu_fill_ms(method, Xtr: np.ndarray, X: np.ndarray, seed: int) -> list[float]:
    """ms per tree per missing wavelength to impute X with `method` fitted on Xtr (fit not timed)."""
    flat_tr, q = Xtr.reshape(-1, Xtr.shape[-1]), X.reshape(-1, X.shape[-1])
    return [1000 * CF.fit_predict(method, wl, flat_tr, q, seed)[1] / len(X) for wl in range(3)]


def diffputer_fill_ms(Xtr: np.ndarray, X: np.ndarray, seed: int, dev) -> list[float] | None:
    """ms per tree per missing wavelength of DiffPuter's sampling; None without a trained model."""
    p = DPF.default_params()
    a = SimpleNamespace(sampling=p["sampling"], max_steps=p["max_steps"], hid=p["dim_t"],
                        chunk=p["chunk"])
    ckpt = C.RUNS / "imputers" / "diffputer" / f"seed{seed}" / f"model_{a.max_steps}steps_{C.SELECT}.pt"
    if not ckpt.exists():
        return None
    DPF.COLS[:] = C.SPEC.imputer_cols
    net, _, _ = DPF.m_step(None, None, a, dev, ckpt, C.signature(Xtr))   # loads and checks it
    mean, std = DPF.scaling(Xtr[..., DPF.COLS].reshape(-1, len(DPF.COLS)))
    z = torch.from_numpy(((X[..., DPF.COLS].reshape(-1, len(DPF.COLS)) - mean) / std / 2)
                         .astype(np.float32)).to(dev)
    trials, N = map(int, a.sampling.split("x"))
    out = []
    for wl in range(3):
        mask = torch.zeros_like(z)
        mask[:, C.SPEC.wavelength_channels[wl]] = 1
        DPF.impute_mask(net, (z * (1 - mask))[:1024], mask[:1024], N=1)       # warm-up
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(trials):
            for i in range(0, len(z), a.chunk):
                DPF.impute_mask(net, (z * (1 - mask))[i:i + a.chunk], mask[i:i + a.chunk], N=N)
        torch.cuda.synchronize()
        out.append(1000 * (time.perf_counter() - t0) / len(X))
    return out


def ms_cell(t) -> str:
    """The ms/tree cell of a table row; * marks a time recorded during the main run."""
    if t.get("ms_per_tree") is None:
        return "--"
    return f"{t['ms_per_tree']:.2f}" + ("*" if t.get("ms_during_run") else "")


@torch.no_grad()
def time_batches(fn, X, device) -> float:
    """ms per tree of fn(pc) over X, batches of EVAL_BATCH, warm-up batches excluded."""
    timer = C.Timer()
    for i in range(0, len(X), C.EVAL_BATCH):
        pc = X[i:i + C.EVAL_BATCH].to(device, copy=True)
        with timer.batch(len(pc)):
            fn(pc).argmax(-1)
    return timer.ms_per_tree()


def with_fill(clf, fill_batch, wl):
    def fn(pc):
        pc[..., C.SPEC.wavelength_channels[wl]] = fill_batch(pc, 0)
        return clf(pc)
    return fn


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_dataset_arg(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trees", type=int, default=1024)
    ap.add_argument("--diffputer-trees", type=int, default=128, help="1 sampling chunk")
    a = ap.parse_args()
    C.init(a.dataset, a.backbone)
    s, dev = a.seed, torch.device("cuda")
    data = C.load_split(s)
    X = data["test"][0][:a.trees]
    clf = C.load_frozen_classifier(s, dev)
    out = {}

    def record(name, per_wl, **info):
        out[name] = {"ms_per_tree": per_wl, **info}
        print(f"{name:12s} " + " / ".join(f"{v:.3f}" for v in per_wl) + " ms/tree", flush=True)

    # frozen classifier on complete input: also the classify part of every fill
    cls_ms = time_batches(clf, X, dev)
    record("complete", [cls_ms] * 3, classify_ms=cls_ms)

    for m in TI.METHODS:
        p = C.CLS_RUNS / "imputers" / m / f"seed{s}" / "imputer.pt"
        if not p.exists():
            continue
        model = W.build(m).to(dev).eval()
        model.load_state_dict(torch.load(p, map_location=dev, weights_only=False)["model_state"])

        def fill_batch_for(wl):
            def fb(pc, _):
                xyz, vis, _ = TI.split(pc, wl)
                return model(xyz, vis, TI.wl_ids(len(pc), wl, dev))
            return fb
        record(m, [time_batches(with_fill(clf, fill_batch_for(wl), wl), X, dev) for wl in range(3)],
               device="cuda")

    p = C.RUNS / "imputers" / "remasker" / f"seed{s}" / "remasker.pt"
    if p.exists():
        TR.COLS[:] = C.SPEC.imputer_cols
        rows = data["train"][0][..., TR.COLS].reshape(-1, len(TR.COLS))
        lo, hi = rows.min(0).values.to(dev), rows.max(0).values.to(dev)
        model = TR.build_model().to(dev).eval()
        model.load_state_dict(torch.load(p, map_location=dev, weights_only=False)["model_state"])
        record("remasker", [time_batches(with_fill(clf, TR.fill_fn(model, wl, lo, hi), wl), X, dev)
                            for wl in range(3)], device="cuda")

    methods = {**RC.METHODS, "retrained": TC.METHODS["retrained"]}
    for m, method in methods.items():
        per_wl = []
        for wl in range(3):
            tag = f"seed{s}" + (f"_miss{wl}" if m == "retrained" else "")
            p = C.CLS_RUNS / m / tag / "model.pt"
            if not p.exists():
                break
            meth = method(s, dev, wl=wl if m == "retrained" else None)
            meth.model.load_state_dict(torch.load(p, map_location=dev, weights_only=False)["model_state"])
            meth.model.eval()
            per_wl.append(time_batches(lambda pc: meth.predict(pc, wl), X, dev))
        if len(per_wl) == 3:
            record(m, per_wl, device="cuda")

    Xtr = data["train"][0].numpy()
    for m in CPU_FILLS:                          # only fills that exist
        if fill_path(m, s).with_suffix(".json").exists():
            fill = cpu_fill_ms(m, Xtr, X.numpy(), s)
            record(m, [f + cls_ms for f in fill], fill_ms=fill, classify_ms=cls_ms,
                   fill_device="cpu", measured="timing pass")
    if fill_path("diffputer", s).with_suffix(".json").exists():
        fill = diffputer_fill_ms(Xtr, X[:a.diffputer_trees].numpy(), s, dev)
        if fill is not None:
            record("diffputer", [f + cls_ms for f in fill], fill_ms=fill, classify_ms=cls_ms,
                   fill_device="cuda", measured="timing pass", trees=a.diffputer_trees)
    meta_p = fill_path("hyperimpute", s).with_suffix(".json")
    if meta_p.exists():
        fill = [json.loads(meta_p.read_text())["fill_ms_per_tree"][str(wl)] for wl in range(3)]
        record("hyperimpute", [f + cls_ms for f in fill], fill_ms=fill, classify_ms=cls_ms,
               fill_device="cpu", measured="during the run (includes fitting)")

    dst = C.CLS_RUNS / "timing.json"
    dst.write_text(json.dumps({"backbone": C.BACKBONE, "seed": s, "trees": len(X), "batch": C.EVAL_BATCH,
                               "warmup_batches": C.WARMUP_BATCHES,
                               "gpu": torch.cuda.get_device_name(), "methods": out}, indent=1))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
