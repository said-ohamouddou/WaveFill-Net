#!/usr/bin/env python3
"""Qualitative figure: per-species distribution of a filled channel, true vs each fill.

For one test seed and one missing wavelength, each test tree is summarised by the mean of
a channel of that wavelength over its points. One figure: one row per channel (default
HeliALS 1550 nm intensity and deviation), one column per source (true values, then each
fill), species on the y-axis. Column titles give each fill's RMSE and test OA (from its
result file); each panel gives eta^2, the share of the per-tree variance explained by
species (how far apart the species are in that channel).

    python -m viz.filled_distributions                       # HeliALS, seed 0, 1550 nm
    python -m viz.filled_distributions --channels 0,1,2,3    # all four channels
    python -m viz.filled_distributions --dataset titan --channels 0

Imputers (cmkan, cmkan_recon, ...) are run from their saved checkpoints
(runs/<dataset>/ptv2/imputers/<name>/seed<s>/imputer.pt); pre-computed fills (knn, linear,
remasker is an imputer too, ...) are read from runs/<dataset>/filled/<name>/seed<s>.npz.
Output: viz/figures/filled_<dataset>_<wl>_seed<s>.pdf, .png and .json (numbers).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import common as C                                         # noqa: E402
import datasets as D                                       # noqa: E402
from wavefill_net import imputers as W                     # noqa: E402
from wavefill_net import train as T                        # noqa: E402

CHANNELS = {"helials": ["intensity", "amplitude", "reflectance", "deviation"],
            "titan": ["intensity"]}
LABELS = {"knn": "$k$NN", "linear": "Linear regression", "mean": "Mean",
          "missforest": "missForest", "hyperimpute": "HyperImpute", "diffputer": "DiffPuter",
          "cmkan_recon": "CM-FastKAN, reconstruction loss", "cmkan": "CM-FastKAN, feature loss (ours)"}
SHORT = {"knn": "$k$NN", "cmkan_recon": "Reconstr.\nloss", "cmkan": "Feature loss\n(ours)"}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
BOX_TRUE, BOX_FILL = "#8c959f", "#4c72b0"
LOG_FLOOR = 1e-5          # a row spanning > 2 orders of magnitude is drawn on a log axis


@torch.no_grad()
def imputer_fill(name, seed, X, wl, device):
    """(n, N, channels of wl) filled by the saved imputer `name` (reported checkpoint)."""
    kind = name.split("_")[0]
    st = torch.load(C.CLS_RUNS / "imputers" / name / f"seed{seed}" / "imputer.pt",
                    map_location=device, weights_only=False)
    model = W.build(kind).to(device)
    model.load_state_dict(st["model_state"])
    model.eval()
    fill = T.fill_fn(model, wl, device)
    return torch.cat([fill(X[i:i + C.EVAL_BATCH].to(device), i).cpu()
                      for i in range(0, len(X), C.EVAL_BATCH)]).numpy()


def get_fill(name, seed, X, wl, device):
    npz = C.RUNS / "filled" / name / f"seed{seed}.npz"
    if npz.exists():
        return np.load(npz)[f"wl{wl}"]
    return imputer_fill(name, seed, X, wl, device)


def result(name, seed, wl):
    """(RMSE of the filled channels, test OA %) from the PTv2 result file, or (None, None)."""
    p = C.CLS_RUNS / "eval" / name / f"seed{seed}.json"
    if not p.exists():
        return None, None
    w = json.loads(p.read_text())["per_wl"][str(wl)]
    return w.get("rmse"), 100 * w["overall_accuracy"]


def eta2(values, y):
    """Between-species share of the variance of the per-tree values."""
    grand = values.mean()
    between = sum((y == c).sum() * (values[y == c].mean() - grand) ** 2 for c in np.unique(y))
    return between / ((values - grand) ** 2).sum()


def plot(rows, cols, y, out, xlabel, width=None):
    """rows: [(channel name, [per-tree values per column])]; cols: [(title, subtitle)].
    width (inches): print width for a paper; every text is then 8 pt and the channel moves to
    the row label so the panels stay narrow."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK, "font.family": "serif"})
    first_true = rows[0][1][0]
    order = sorted(np.unique(y), key=lambda c: np.median(first_true[y == c]))   # same in every panel
    names = [f"{D.SPECIES[c]} ({(y == c).sum()})" for c in order]
    fs = 8 if width else 7.5
    size = ((width, 2.25 * len(rows) + 0.75) if width
            else (1.75 * len(cols) + 0.9, 2.55 * len(rows) + 0.35))
    fig, axes = plt.subplots(len(rows), len(cols), squeeze=False, sharey=True, figsize=size)
    for r, (chan, values) in enumerate(rows):
        lo = min(np.percentile(v, 0.5) for v in values)
        hi = max(np.percentile(v, 99.5) for v in values)
        log = hi / max(lo, LOG_FLOOR) > 100          # values spanning orders of magnitude
        if log:
            lo = max(lo, LOG_FLOOR)
        for k, (ax, v) in enumerate(zip(axes[r], values)):
            shown = np.maximum(v, LOG_FLOOR) if log else v     # eta^2 below uses the raw v
            bp = ax.boxplot([shown[y == c] for c in order], vert=False, widths=0.6, whis=(5, 95),
                            showfliers=False, patch_artist=True,
                            medianprops=dict(color=INK, linewidth=1.2))
            for b in bp["boxes"]:
                b.set(facecolor=BOX_TRUE if k == 0 else BOX_FILL, alpha=0.55,
                      edgecolor=MUTED, linewidth=0.6)
            for part in ("whiskers", "caps"):
                for line in bp[part]:
                    line.set(color=MUTED, linewidth=0.6)
            if r == 0:
                title, sub = cols[k]
                ax.set_title(title + ("\n" + sub if sub else ""), fontsize=fs, color=INK, pad=4)
            if log:
                ax.set_xscale("log")
                if width:
                    from matplotlib.ticker import LogLocator
                    ax.xaxis.set_major_locator(LogLocator(numticks=3))
                    ax.xaxis.set_minor_locator(LogLocator(subs=(), numticks=3))
            elif width:
                ax.locator_params(axis="x", nbins=3)
            ax.set_xlim(lo, hi * (1.5 if log else 1))
            ax.grid(axis="x", color=GRID, linewidth=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=2, labelsize=fs if width else 7)
            lab = f"$\\eta^2$ = {eta2(v, y):.2f}"
            if not width:
                lab = f"{xlabel} {chan}{' (log)' if log else ''}\n" + lab
            ax.set_xlabel(lab, fontsize=fs, color=INK)
        axes[r][0].set_yticks(range(1, len(order) + 1), names)
        if width:
            axes[r][0].set_ylabel(f"{xlabel} {chan}{' (log)' if log else ''}", fontsize=fs, color=INK)
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out.with_suffix('.pdf')} and .png")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="helials", choices=list(CHANNELS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wl", type=int, default=0, help="missing wavelength (0 = 1550 nm)")
    p.add_argument("--channels", default=None,
                   help="channels of that wavelength, one row each (default HeliALS 0,3 = "
                        "intensity, deviation; Titan 0)")
    p.add_argument("--methods", default="knn,cmkan_recon,cmkan")
    p.add_argument("--width", type=float, default=None,
                   help="print width in inches (paper version, 8 pt text, short titles)")
    args = p.parse_args()
    chans = [int(c) for c in (args.channels or ("0,3" if args.dataset == "helials" else "0")).split(",")]
    C.init(args.dataset, "ptv2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = C.load_split(args.seed)["test"]
    y = y.numpy()
    methods = args.methods.split(",")
    fills = {m: get_fill(m, args.seed, X, args.wl, device) for m in methods}
    cols, stats = [("True" if args.width else "True values", "")], {}
    for m in methods:
        rmse, oa = result(m, args.seed, args.wl)
        title = SHORT.get(m, m) if args.width else LABELS.get(m, m)
        sub = "" if rmse is None else (f"RMSE {rmse:.3f}\nOA {oa:.1f}%" if args.width
                                       else f"RMSE {rmse:.3f}, OA {oa:.1f}%")
        cols.append((title, sub))
        stats[m] = {"rmse_all_channels": rmse, "oa": oa}
    rows = []
    for ch in chans:
        name = CHANNELS[args.dataset][ch]
        true = X[..., C.SPEC.wavelength_channels[args.wl][ch]].numpy().mean(1)   # per-tree mean
        values = [true] + [fills[m][..., ch].mean(1) for m in methods]
        rows.append((name, values))
        stats[f"eta2_{name}"] = {src: float(eta2(v, y)) for src, v in zip(["true"] + methods, values)}
        print(f"eta2 {name:12s}", {k: round(v, 2) for k, v in stats[f"eta2_{name}"].items()})
    wl = C.SPEC.wl_names[args.wl]
    out = ROOT / "viz" / "figures" / (f"filled_{args.dataset}_{wl}_seed{args.seed}"
                                      + ("_paper" if args.width else ""))
    plot(rows, cols, y, out, f"mean {wl.replace('nm', ' nm')}", args.width)
    out.with_suffix(".json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
