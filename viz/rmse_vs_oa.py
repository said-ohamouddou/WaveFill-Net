#!/usr/bin/env python3
"""Figure: fill error (RMSE) against accuracy (average test OA), PTv2, both datasets.

One point per method (mean over 5 seeds, error bars = SD over seeds; DiffPuter one seed,
hollow). The reconstruction-loss CM-FastKAN of the objective ablation is joined by an arrow to
the feature-loss CM-FastKAN: the same network, only the loss differs. Dashed lines: the
complete-input classifier and the classifiers retrained per missing wavelength. Zero fill
is far off the axes (RMSE 0.33-0.35, OA 17-44 %) and is left out.

    python viz/rmse_vs_oa.py            # -> viz/figures/rmse_vs_oa_ptv2.pdf / .png
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = [("helials", "HeliALS"), ("titan", "Titan")]
BASELINES = ["mean", "linear", "knn", "missforest", "hyperimpute", "remasker", "diffputer"]
WFN = ["mlp", "relukan", "fastkan", "cmrelukan", "cmkan"]
LABEL = {"knn": "$k$NN", "linear": "Linear reg.", "diffputer": "DiffPuter\n(seed 0)",
         "mlp": "MLP", "cmkan": "CM-FastKAN", "mean": "Mean"}
INK, MUTED, GRID = "#1f2328", "#3d4450", "#d8dee4"
FS = 9.5                       # text size (pt) at print width
GREY, BLUE, ORANGE = "#8c959f", "#2166ac", "#d6604d"


def rows(ds):
    J = json.load(open(ROOT / "runs" / ds / "ptv2" / "tables" / "comparison.json"))
    return {r["key"]: r for r in (J["rows"] if isinstance(J, dict) else J)}


# per-dataset layout of the annotations (data coordinates; tuned for the PTv2 results)
LAYOUT = {
    "helials": dict(xlim=(0.045, 0.125), ylim=(59.5, 78.5),
                    box=(0.0572, 0.0662, 61.3, 67.6), box_label=(0.0675, 61.9, "left"),
                    kan_label=(0.0745, 75.4, "right"), cm_label=(0.1, 75.2),
                    arrow_label=(0.0665, 70.4, "right"),
                    points={"mlp": (5, -3, "left"), "diffputer": (6, -1, "left")}),
    "titan": dict(xlim=(0.135, 0.245), ylim=(55.5, 77.5),
                  box=(0.1655, 0.1865, 65.4, 69.9), box_label=(0.1885, 66.2, "left"),
                  kan_label=(0.2015, 74.3, "left"), cm_label=(0.176, 73.8),
                  arrow_label=(0.1505, 65.4, "center"),
                  points={"mlp": (5, -4, "left"), "diffputer": (0, 7, "center"),
                          "mean": (-6, -2, "right")}),
}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.size": FS, "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "mathtext.fontset": "dejavusans", "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
    obj = json.load(open(ROOT / "ablation_studies" / "results" / "objective.json"))
    fig, axes = plt.subplots(2, 1, figsize=(4.77, 5.9))
    for ax, (ds, title) in zip(axes, DATASETS):
        R, L = rows(ds), LAYOUT[ds]
        ax.set_xlim(*L["xlim"]); ax.set_ylim(*L["ylim"])
        for ref, lab, ls in (("complete", "complete input", (0, (4, 2))), ("retrained", "retrained", (0, (1, 1.5)))):
            y = R[ref]["oa_avg"][0]
            ax.axhline(y, color=MUTED, lw=0.7, ls=ls, zorder=1)
            ax.text(0.015, y + 0.25, lab, transform=ax.get_yaxis_transform(), ha="left", va="bottom",
                    fontsize=FS, color=MUTED)
        # fill baselines: one light box around the tight cluster
        x0, x1, y0, y1 = L["box"]
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.0015",
                                    mutation_aspect=(y1 - y0) / (x1 - x0) * 0.5, fc="#eef1f4", ec="none", zorder=0))
        bx, by, bha = L["box_label"]
        ax.text(bx, by, "fill baselines", fontsize=FS, color=MUTED, ha=bha, va="center")
        for k in BASELINES:
            r = R[k]
            hollow = k == "diffputer"
            ax.errorbar(r["rmse"][0], r["oa_avg"][0], yerr=r["oa_avg"][1] or None, fmt="none",
                        ecolor=GREY, elinewidth=0.6, alpha=0.6, zorder=2)
            ax.scatter(r["rmse"][0], r["oa_avg"][0], s=22, zorder=3, lw=1.0,
                       fc="white" if hollow else GREY, ec=GREY)
        for k in WFN:
            r = R[k]
            ax.errorbar(r["rmse"][0], r["oa_avg"][0], yerr=r["oa_avg"][1], fmt="none", ecolor=BLUE,
                        elinewidth=0.6, alpha=0.5, zorder=2)
            ax.scatter(r["rmse"][0], r["oa_avg"][0], s=70 if k == "cmkan" else 22,
                       marker="*" if k == "cmkan" else "o", zorder=4, fc=BLUE, ec="white", lw=0.6)
        # labelled points
        for k, (dx, dy, ha) in L["points"].items():
            r = R[k]
            ax.annotate(LABEL[k], (r["rmse"][0], r["oa_avg"][0]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=FS, color=INK, ha=ha, va="center" if dy in (-1, -2, -3, -4) else "bottom")
        kx, ky, kha = L["kan_label"]
        ax.text(kx, ky, "KAN variants", fontsize=FS, color=BLUE, ha=kha, va="center")
        cm = R["cmkan"]
        ax.annotate("CM-FastKAN", (cm["rmse"][0], cm["oa_avg"][0]), xytext=L["cm_label"], fontsize=FS,
                    color=INK, fontweight="bold", ha="left" if ds == "helials" else "center",
                    va="center" if ds == "helials" else "bottom",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4))
        # objective ablation: same network, reconstruction loss -> feature loss
        rec, fea = obj[ds]["cmkan_recon"], obj[ds]["cmkan"]
        ax.scatter(rec["rmse"], rec["oa"][0], s=30, marker="D", zorder=5, fc=ORANGE, ec="white", lw=0.6)
        ax.annotate("", xy=(fea["rmse"], fea["oa"][0]), xytext=(rec["rmse"], rec["oa"][0]),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.1, shrinkA=4, shrinkB=7), zorder=4)
        axx, axy, aha = L["arrow_label"]
        ax.text(axx, axy, "same network,\nonly the loss\nchanged", fontsize=FS, color=ORANGE, ha=aha,
                va="center", linespacing=1.15)
        ax.set_title(title, fontsize=FS, color=INK, pad=4, fontweight="bold")
        ax.set_xlabel("RMSE of the filled channels (lower = closer to measured)", fontsize=FS)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, labelsize=FS - 0.5)
        ax.locator_params(axis="x", nbins=6)
    for ax in axes:
        ax.set_ylabel("average OA (%)", fontsize=FS)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GREY, label="fill baseline"),
               plt.Line2D([], [], marker="o", ls="", color=BLUE, label="ours: feature loss"),
               plt.Line2D([], [], marker="D", ls="", color=ORANGE, label="ours: reconstr. loss")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=FS, frameon=False,
               handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.2)
    out = ROOT / "viz" / "figures" / "rmse_vs_oa_ptv2"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=220)
    print("wrote", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
