#!/usr/bin/env python3
"""Classifier-transfer ablation: does an imputer trained through one frozen classifier
still help another one?

Each saved imputer of seed s (trained through backbone SRC) fills the test trees, which are
then classified by the frozen classifier of seed s of another backbone TGT (same split, so
no tree is in both training and test). Evaluation only, no training.

  cmkan        trained through PTv2, DGCNN or PointNet -> the other two backbones
  cmkan_recon  (reconstruction loss, objective ablation; PTv2 run) -> DGCNN, PointNet

Native results (SRC = TGT) and the kNN / retrained references come from the main run.
The LaTeX table shades native cells with cellcolor (needs the xcolor package with option table).
Results: ablation_studies/results/transfer/<dataset>/<name>_<src>_to_<tgt>_seed<s>.json;
summary: ablation_studies/results/transfer.json, tab_transfer.tex (printed too).

    python -m ablation_studies.transfer                    # run (resumable) + summary
    python -m ablation_studies.transfer --summary          # summary only
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import common as C                                  # noqa: E402
from wavefill_net import imputers as W              # noqa: E402
from wavefill_net import train as T                 # noqa: E402

OUT = ROOT / "ablation_studies" / "results"
BBS = ["ptv2", "dgcnn", "pointnet"]
DATASETS = ["helials", "titan"]
PAIRS = [("cmkan", s, t) for s in BBS for t in BBS if s != t] \
    + [("cmkan_recon", "ptv2", t) for t in ("dgcnn", "pointnet")]
KEEP = ("overall_accuracy", "macro_f1", "rmse")
LABELS = {"helials": "HeliALS", "titan": "Optech Titan"}


def result_path(ds, name, src, tgt, seed):
    return OUT / "transfer" / ds / f"{name}_{src}_to_{tgt}_seed{seed}.json"


@torch.no_grad()
def load_imputer(ds, name, src, seed, device):
    st_ = torch.load(ROOT / "runs" / ds / src / "imputers" / name / f"seed{seed}" / "imputer.pt",
                     map_location=device, weights_only=False)
    model = W.build(name.split("_")[0]).to(device)
    model.load_state_dict(st_["model_state"])            # reported (highest val OA) checkpoint
    return model.eval()


def run(seeds, device):
    for ds in DATASETS:
        for tgt in BBS:
            todo = [(n, s, t) for n, s, t in PAIRS if t == tgt]
            for seed in seeds:
                missing = [(n, s) for n, s, _ in todo if not result_path(ds, n, s, tgt, seed).exists()]
                if not missing:
                    continue
                C.init(ds, tgt)                          # CLS_RUNS -> target backbone
                data = C.load_split(seed)
                Xte, yte = data["test"]
                clf = C.load_frozen_classifier(seed, device)
                for name, src in missing:
                    t0 = time.time()
                    model = load_imputer(ds, name, src, seed, device)
                    per_wl = {}
                    for wl in range(3):
                        m = C.eval_fill(clf, Xte, yte.numpy(), wl, T.fill_fn(model, wl, device), device)
                        per_wl[str(wl)] = {k: float(m[k]) for k in KEEP}
                    p = result_path(ds, name, src, tgt, seed)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps({"dataset": ds, "imputer": name, "trained_through": src,
                                             "tested_with": tgt, "seed": seed, "per_wl": per_wl,
                                             "classifier_id": C.classifier_id(seed)}, indent=1))
                    oa = [100 * per_wl[str(w)]["overall_accuracy"] for w in range(3)]
                    print(f"[{ds} {name} {src}->{tgt} seed{seed}] OA "
                          + "/".join(f"{x:.2f}" for x in oa) + f"  avg {np.mean(oa):.2f}"
                          f"  ({time.time() - t0:.0f}s)", flush=True)
                del clf
                torch.cuda.empty_cache()


def avg_oa(per_wl):
    return 100 * sum(per_wl[str(w)]["overall_accuracy"] for w in range(3)) / 3


def main_eval(ds, bb, name):
    """{seed: avg OA} of a main-run method on backbone bb."""
    d = ROOT / "runs" / ds / bb / "eval" / name
    return {int(p.stem[4:]): avg_oa(json.loads(p.read_text())["per_wl"])
            for p in sorted(d.glob("seed[0-9].json"))}


def transfer_eval(ds, name, src, tgt):
    d = OUT / "transfer" / ds
    return {int(p.stem.rsplit("seed", 1)[1]): avg_oa(json.loads(p.read_text())["per_wl"])
            for p in sorted(d.glob(f"{name}_{src}_to_{tgt}_seed[0-9].json"))}


def summary():
    """Rows: what filled the trees; columns: the classifier that classified them."""
    rows = [("cmkan", b, f"CM-KAN, trained through {C.BACKBONE_LABELS[b]}") for b in BBS] \
        + [("cmkan_recon", "ptv2", "CM-KAN, reconstruction loss"),
           ("knn", None, "$k$NN (reference)"), ("retrained", None, "Retrained (reference)")]
    res = {}
    for ds in DATASETS:
        res[ds] = {}
        print(f"\n{LABELS[ds]}: avg OA (%) over the 3 missing wavelengths, mean ± SD over seeds")
        print(f"{'filled by':38s} " + " ".join(f"{C.BACKBONE_LABELS[t]:>15s}" for t in BBS))
        for name, src, lab in rows:
            cells = {}
            for tgt in BBS:
                # main-run result (references, native imputer) or a transfer result
                v = main_eval(ds, tgt, name) if src in (None, tgt) else transfer_eval(ds, name, src, tgt)
                if not v:
                    continue
                cells[tgt] = {"mean": st.mean(v.values()),
                              "sd": st.stdev(v.values()) if len(v) > 1 else None,
                              "n": len(v), "native": src == tgt}
            res[ds][f"{name}:{src}"] = {"label": lab, "cells": cells}
            print(f"{lab:38s} " + " ".join(
                (f"{cells[t]['mean']:6.2f}±{cells[t]['sd'] or 0:4.2f}{'*' if cells[t]['native'] else ' '}"
                 if t in cells else f"{'-':>15s}").rjust(15) for t in BBS))
        print("* native (imputer tested with the classifier it was trained through)")
    OUT.mkdir(exist_ok=True)
    (OUT / "transfer.json").write_text(json.dumps(res, indent=1))
    (OUT / "tab_transfer.tex").write_text(latex(res, rows))
    print(f"\nwrote {OUT / 'transfer.json'} and {OUT / 'tab_transfer.tex'}")


def latex(res, rows):
    L = [r"\begin{table}[tbp]", r"\centering", r"\renewcommand{\baselinestretch}{1}\footnotesize",
         r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Classifier transfer: average OA (\%) over the three missing wavelengths "
         r"(mean\,$\pm$\,SD over 5 seeds) when the test trees filled by an imputer are classified "
         r"by the frozen classifier of each backbone (same seed). Shaded: the imputer is tested "
         r"with the classifier it was trained through.}",
         r"\label{tab:transfer}",
         r"\begin{tabular}{@{}l" + "r" * (3 * len(res)) + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{LABELS[d]}}}" for d in res) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(res))),
         r"Filled by $\downarrow$ / tested with $\rightarrow$ & "
         + " & ".join([C.BACKBONE_LABELS[t] for t in BBS] * len(res)) + r" \\", r"\midrule"]
    for name, src, lab in rows:
        if name == "knn":
            L.append(r"\midrule")
        cells = []
        for d in res:
            c = res[d].get(f"{name}:{src}", {}).get("cells", {})
            for t in BBS:
                if t not in c:
                    cells.append("--")
                    continue
                x = c[t]
                s = f"{x['mean']:.2f}" + (rf"\,$\pm$\,{x['sd']:.2f}" if x["sd"] is not None else "")
                if x["native"]:
                    s = r"\cellcolor{black!8}" + s
                cells.append(s)
        L.append(lab + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--summary", action="store_true", help="only print and write the summary")
    args = p.parse_args()
    if not args.summary:
        run(C.parse_seeds(args.seeds), torch.device("cuda"))
    C.init("helials", "ptv2")
    summary()


if __name__ == "__main__":
    main()
