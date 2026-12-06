#!/usr/bin/env python3
"""Qualitative figure: example test trees with the missing wavelength filled by each method.

One row per tree, side views (x-z, points drawn far-to-near along y). Columns:
  true intensity | kNN | CM-FastKAN reconstruction loss | CM-FastKAN feature loss   (one colour scale)
  true deviation | CM-FastKAN feature loss deviation                            (log colour scale)
Under each fill: the frozen PTv2's prediction for this tree (correct or not) and the
method's recall for the tree's species over all test trees, so the single tree is read
against the whole test set.

Trees are chosen by a fixed rule, not by eye (stated in the figure caption):
  --pick disagree (default): per species, among the trees that the complete input classifies
      correctly, CM-FastKAN (feature loss) classifies correctly and kNN and the reconstruction-loss
      CM-FastKAN both misclassify, the one whose true mean intensity is closest to the species
      median (falls back to "typical" if there is none);
  --pick typical: the same without the condition on the fills.
Default species: the three where the feature loss gains most recall over kNN, or --species.

    python -m viz.tree_examples                          # HeliALS, seed 0, 1550 nm
    python -m viz.tree_examples --species Pine,Birch,Oak
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import common as C                                          # noqa: E402
import datasets as D                                        # noqa: E402
from viz.filled_distributions import CHANNELS, LABELS, get_fill  # noqa: E402

METHODS = ["knn", "cmkan_recon", "cmkan"]
INK, MUTED, GOOD, BAD = "#1f2328", "#59636e", "#1f5fa8", "#c2410c"   # blue / orange: safe for colour-blind readers


def predictions(name, seed, wl):
    """Predicted class per test tree with wavelength wl filled by `name` (PTv2, seed)."""
    probs = np.load(C.CLS_RUNS / "eval" / name / f"seed{seed}_probs.npz")
    return probs[f"wl{wl}"].argmax(1)


def complete_predictions(seed):
    return np.load(C.CLS_RUNS / "eval" / "full" / f"seed{seed}_probs.npz")["complete"].argmax(1)


def pick_trees(species, y, true_mean, pred_complete, preds, rule):
    """Per species: the tree closest to the species median of true_mean among the eligible
    ones (see the module docstring)."""
    out = []
    for c in species:
        ok = (y == c) & (pred_complete == c)
        idx = np.where(ok)[0]
        if rule == "disagree":
            dis = ok & (preds["cmkan"] == c) & (preds["knn"] != c) & (preds["cmkan_recon"] != c)
            if dis.any():
                idx = np.where(dis)[0]
        med = np.median(true_mean[y == c])
        out.append(int(idx[np.argmin(np.abs(true_mean[idx] - med))]))
    return out


def side_view(ax, pc, values, cmap, norm):
    """Scatter x-z coloured by values, far points first (by y)."""
    o = np.argsort(-pc[:, 1])
    ax.scatter(pc[o, 0], pc[o, 2], c=values[o], cmap=cmap, norm=norm, s=1.6, linewidths=0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plot_paper(width, trees, X, y, sel_true, sel_fill, true_dev, feat_dev, preds, pred_complete,
               recall, n_int, n_dev, cm_int, cm_dev, wl_name, out):
    """Paper version: sans-serif 8 pt text, light panels, prediction tags with a tick or a
    cross (so correct/wrong is not shown by colour alone), thin colour bars."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif",
                         "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans"})
    PANEL = "#f4f6f8"
    TAG = {True: ("#dbe8f6", "#174a85"), False: ("#fbe3d6", "#9a3412"), None: ("#e9ecef", INK)}
    wln = wl_name.replace("nm", " nm")
    cols = ["True", "$k$NN", "Reconstr.\nloss", "Feature\nloss", "True", "Feature\nloss"]
    fig, axes = plt.subplots(len(trees), 6, figsize=(width, 1.5 * len(trees) + 1.25), squeeze=False)
    fig.subplots_adjust(left=0.14, right=0.995, top=0.84, bottom=0.15, wspace=0.12, hspace=0.62)
    for r, t in enumerate(trees):
        pc, c = X[t].numpy(), y[t]
        panels = [(sel_true[r], cm_int, n_int, None)] \
            + [(sel_fill[m][r], cm_int, n_int, m) for m in METHODS] \
            + [(true_dev[r], cm_dev, n_dev, None), (feat_dev[r], cm_dev, n_dev, None)]
        for k, (vals, cmap, norm, m) in enumerate(panels):
            ax = axes[r][k]
            ax.add_patch(FancyBboxPatch((0.02, -0.02), 0.96, 1.04, boxstyle="round,pad=0,rounding_size=0.06",
                                        transform=ax.transAxes, facecolor=PANEL, edgecolor="none",
                                        zorder=0, clip_on=False))
            o = np.argsort(-pc[:, 1])
            ax.scatter(pc[o, 0], pc[o, 2], c=vals[o], cmap=cmap, norm=norm, s=1.3, linewidths=0, zorder=2)
            ax.set_aspect("equal", adjustable="datalim")       # same panel size in every row
            ax.margins(0.12)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(cols[k], fontsize=8, color=INK, pad=4,
                             fontweight="bold" if k in (3, 5) else "normal")
            if k == 0 or m is not None:                 # prediction tag under the panel
                p = pred_complete[t] if m is None else preds[m][t]
                ok = None if m is None else bool(p == c)
                mark = "\u2713" if (ok is None or ok) else "\u2717"
                txt = f"{mark} {D.SPECIES[p]}" + ("" if m is None else f"\n{100 * recall[m][c]:.0f}%")
                bg, fg = TAG[ok]
                ax.text(0.5, -0.06, txt, transform=ax.transAxes, ha="center", va="top", fontsize=8,
                        color=fg, linespacing=1.15,
                        bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.4", fc=bg, ec="none"))
        pos = axes[r][0].get_position()
        fig.text(0.005, (pos.y0 + pos.y1) / 2, f"$\\bf{{{D.SPECIES[c]}}}$\ntree {t}", ha="left",
                 va="center", fontsize=8, color=INK, linespacing=1.3)
    # group headers with a colour bar matching each colour scale
    for (a, b), lab, col in [((0, 3), f"{wln} intensity", "#2b6cb0"), ((4, 5), f"{wln} deviation", "#c05621")]:
        x0, x1 = axes[0][a].get_position().x0, axes[0][b].get_position().x1
        y0 = axes[0][a].get_position().y1 + 0.072
        fig.text((x0 + x1) / 2, y0 + 0.006, lab, ha="center", va="bottom", fontsize=8, color=INK,
                 fontweight="bold")
        fig.add_artist(plt.Line2D([x0 + 0.008, x1 - 0.008], [y0] * 2, color=col, lw=1.6,
                                  solid_capstyle="round"))
    # thin colour bars without outline
    for (a, b), cmap, norm, lab in [((0, 3), cm_int, n_int, f"{wln} intensity (normalised)"),
                                    ((4, 5), cm_dev, n_dev, f"{wln} deviation (log)")]:
        x0, x1 = axes[-1][a].get_position().x0, axes[-1][b].get_position().x1
        cax = fig.add_axes([x0 + 0.03, 0.062, x1 - x0 - 0.06, 0.009])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.outline.set_visible(False)
        cb.set_label(lab, fontsize=8, color=MUTED, labelpad=2)
        cb.ax.tick_params(labelsize=8, length=0, pad=2, colors=MUTED)
        if a == 0:
            cb.ax.locator_params(nbins=4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=220)
    print(f"wrote {out.with_suffix('.pdf')} and .png")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="helials", choices=["helials"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wl", type=int, default=0, help="missing wavelength (0 = 1550 nm)")
    p.add_argument("--species", default=None, help="comma list, e.g. Pine,Birch,Oak")
    p.add_argument("--pick", choices=["disagree", "typical"], default="disagree")
    p.add_argument("--n", type=int, default=3, help="number of species if --species is not given")
    p.add_argument("--width", type=float, default=None,
                   help="print width in inches (paper version: 8 pt text, short labels)")
    args = p.parse_args()
    C.init(args.dataset, "ptv2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = C.load_split(args.seed)["test"]
    y = y.numpy()
    wl, chans = args.wl, C.SPEC.wavelength_channels[args.wl]
    ci, cd = CHANNELS[args.dataset].index("intensity"), CHANNELS[args.dataset].index("deviation")
    fills = {m: get_fill(m, args.seed, X, wl, device) for m in METHODS}
    preds = {m: predictions(m, args.seed, wl) for m in METHODS}
    pred_complete = complete_predictions(args.seed)
    recall = {m: {c: float((preds[m][y == c] == c).mean()) for c in np.unique(y)} for m in METHODS}

    if args.species:
        species = [D.SPECIES.index(s) for s in args.species.split(",")]
    else:
        gain = {c: recall["cmkan"][c] - recall["knn"][c] for c in np.unique(y)}
        species = sorted(gain, key=gain.get, reverse=True)[:args.n]
    true_int = X[..., chans[ci]].numpy()
    trees = pick_trees(species, y, true_int.mean(1), pred_complete, preds, args.pick)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    fs = 8 if args.width else 7
    plt.rcParams.update({"font.size": fs, "font.family": "serif"})
    cm_int = LinearSegmentedColormap.from_list("int", plt.cm.Blues(np.linspace(0.25, 1, 256)))
    cm_dev = LinearSegmentedColormap.from_list("dev", plt.cm.Oranges(np.linspace(0.2, 1, 256)))

    sel_true = true_int[trees]
    sel_fill = {m: fills[m][trees][..., ci] for m in METHODS}
    allv = np.concatenate([sel_true.ravel()] + [v.ravel() for v in sel_fill.values()])
    n_int = Normalize(*np.percentile(allv, [2, 98]))
    true_dev = np.maximum(X[trees][..., chans[cd]].numpy(), 1e-5)
    feat_dev = np.maximum(fills["cmkan"][trees][..., cd], 1e-5)
    n_dev = LogNorm(1e-5, max(np.percentile(feat_dev, 98), 1e-3))

    if args.width:                                      # paper version
        out = ROOT / "viz" / "figures" / (f"trees_{args.dataset}_{C.SPEC.wl_names[wl]}"
                                          f"_seed{args.seed}_{args.pick}_paper")
        plot_paper(args.width, trees, X, y, sel_true, sel_fill, true_dev, feat_dev, preds,
                   pred_complete, recall, n_int, n_dev, cm_int, cm_dev, C.SPEC.wl_names[wl], out)
        print(f"rule {args.pick}; species:", [D.SPECIES[c] for c in species], "trees:", trees)
        return
    cols = ["True", "$k$NN", "Reconstruction\nloss", "Feature loss\n(ours)", "True", "Feature loss\n(ours)"]
    size = (args.width, 1.45 * len(trees) + 1.3) if args.width else (7.2, 2.05 * len(trees) + 0.7)
    fig, axes = plt.subplots(len(trees), 6, figsize=size, squeeze=False)
    wln = C.SPEC.wl_names[wl].replace("nm", " nm")
    for r, t in enumerate(trees):
        pc = X[t].numpy()
        c = y[t]
        panels = [(sel_true[r], cm_int, n_int, None)] \
            + [(sel_fill[m][r], cm_int, n_int, m) for m in METHODS] \
            + [(true_dev[r], cm_dev, n_dev, None), (feat_dev[r], cm_dev, n_dev, None)]
        for k, (vals, cmap, norm, m) in enumerate(panels):
            ax = axes[r][k]
            side_view(ax, pc, vals, cmap, norm)
            if r == 0:
                ax.set_title(cols[k], fontsize=fs, color=INK)
            if m is None:
                lab, col = "", MUTED
                if k == 0:
                    lab = (D.SPECIES[pred_complete[t]] if args.width
                           else f"complete input: {D.SPECIES[pred_complete[t]]}")
            else:
                ok = preds[m][t] == c
                lab = (f"{D.SPECIES[preds[m][t]]}\n({100 * recall[m][c]:.0f}%)" if args.width else
                       f"{'correct' if ok else 'wrong'}: {D.SPECIES[preds[m][t]]}\n"
                       f"{D.SPECIES[c]} recall {100 * recall[m][c]:.0f}%")
                col = GOOD if ok else BAD
            ax.text(0.5, -0.02, lab, transform=ax.transAxes, ha="center", va="top",
                    fontsize=fs if args.width else 6.5, color=col)
        axes[r][0].set_ylabel(f"{D.SPECIES[c]}\n(tree {t})" if args.width else f"{D.SPECIES[c]} (tree {t})",
                              fontsize=fs, color=INK)
        axes[r][0].yaxis.set_label_coords(-0.08, 0.5)
    if args.width:
        fig.subplots_adjust(left=0.1, right=0.99, top=0.85, bottom=0.17, wspace=0.12, hspace=0.5)
    else:
        fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.12, wspace=0.08, hspace=0.45)
    for (a, b), lab in [((0, 3), f"{wln} intensity"), ((4, 5), f"{wln} deviation")]:
        x0, x1 = axes[0][a].get_position().x0, axes[0][b].get_position().x1
        y0 = axes[0][a].get_position().y1 + (0.075 if args.width else 0.045)
        fig.text((x0 + x1) / 2, y0, lab, ha="center", va="bottom", fontsize=fs, color=INK,
                 fontweight="bold")
        fig.add_artist(plt.Line2D([x0 + 0.01, x1 - 0.01], [y0 - 0.004] * 2, color=MUTED, lw=0.6))
    # colour bars: intensity under columns 0-3, deviation under columns 4-5
    for (a, b), cmap, norm, lab in [((0, 3), cm_int, n_int, f"{wln} intensity (normalised)"),
                                    ((4, 5), cm_dev, n_dev, f"{wln} deviation (log)")]:
        x0 = axes[-1][a].get_position().x0
        x1 = axes[-1][b].get_position().x1
        pad = 0.035 if args.width else 0.01
        cax = fig.add_axes([x0 + pad, 0.075 if args.width else 0.045, x1 - x0 - 2 * pad, 0.012])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                          orientation="horizontal")
        cb.set_label(lab, fontsize=fs, color=INK)
        cb.ax.tick_params(labelsize=fs if args.width else 6, length=2)
    if not args.width:                                  # the paper version: in the figure caption
        fig.suptitle(f"{C.SPEC.label} test trees, {wln} missing, PTv2, seed {args.seed}",
                     fontsize=8, color=INK, y=0.995)
    out = ROOT / "viz" / "figures" / (f"trees_{args.dataset}_{C.SPEC.wl_names[wl]}_seed{args.seed}_{args.pick}" + ("_paper" if args.width else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=220)
    print(f"rule {args.pick}; species:", [D.SPECIES[c] for c in species], "trees:", trees)
    for m in METHODS:
        print(f"{m:12s} recall", {D.SPECIES[c]: round(100 * recall[m][c]) for c in species},
              "pred", [D.SPECIES[preds[m][t]] for t in trees])
    print(f"wrote {out.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
