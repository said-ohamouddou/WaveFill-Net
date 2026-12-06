#!/usr/bin/env python3
"""Comparison tables from the result files in CLS_RUNS/eval/ (written to CLS_RUNS/tables/).

Mean +- SD over seeds, wavelengths averaged within a seed first. Each method is compared
with WaveFill-Net (CM-KAN) by its mean difference in OA and macro-F1. A result file
is left out, with a warning, if its trees, budget or frozen classifier differ.

    python make_tables.py --dataset helials
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np

import common as C
from baselines import classical_fill as CF
from baselines import diffputer_fill as DPF
from baselines import hyperimpute_fill as HF
from baselines import remasker as RM
import timing as TM

ROWS = [  # (key, label, group)
    ("zero", "Zero fill", "Classical imputers"),
    ("mean", "Mean fill", "Classical imputers"),
    ("linear", "Linear regression", "Classical imputers"),
    ("knn", "kNN ($k$=10) (2001)", "Classical imputers"),
    ("missforest", "missForest (2012)", "Classical imputers"),
    ("hyperimpute", "HyperImpute (2022)", "Classical imputers"),
    ("remasker", "ReMasker (2024)", "Learned imputers"),
    ("diffputer", "DiffPuter (2025)", "Learned imputers"),
    ("mlp", "WaveFill-Net (MLP)", "Learned imputers"),
    ("relukan", "WaveFill-Net (ReLU-KAN)", "Learned imputers"),
    ("fastkan", "WaveFill-Net (FastKAN)", "Learned imputers"),
    ("cmrelukan", "WaveFill-Net (CM-ReLU-KAN)", "Learned imputers"),
    ("cmkan", "WaveFill-Net (CM-KAN)", "Learned imputers"),
    ("moddrop", "ModDrop (2016)", "Robust classifiers"),
    ("dgd", "DGD student (2023)", "Robust classifiers"),
    ("complete", "Complete input", "References"),
    ("retrained", "Retrained per wavelength", "References"),
]
REFERENCE = "cmkan"
WAVEFILL = ("mlp", "relukan", "fastkan", "cmrelukan", "cmkan")
ANY_BUDGET = False


DEFAULT_BUDGET = {  # budget each method's result file must record
    **{m: {"epochs": C.CLS_RECIPE["epochs"], "tau": C.CLS_RECIPE["logit_adjust_tau"],
           "select": C.OA_SELECT} for m in ("full", "moddrop", "dgd", "retrained")},
    **{m: {"epochs": C.IMP_RECIPE["epochs"], "loss": C.IMP_RECIPE["loss"], "select": C.OA_SELECT}
       for m in WAVEFILL},
    "remasker": RM.default_budget(),
    # pre-computed fills: the params their result file records
    **{m: CF.PARAMS.get(m, {}) for m in ("zero", "mean", "linear", "knn", "missforest")},
    "hyperimpute": HF.default_params(),
    "diffputer": DPF.default_params(),
}


def load(method):
    d = C.CLS_RUNS / "eval" / method
    if not d.exists():
        return {}
    return {int(p.stem[4:]): json.loads(p.read_text()) for p in sorted(d.glob("seed*.json"))}


def valid(method, seed, r, full):
    """Why result r cannot be used, or None."""
    f = full.get(seed)
    if f is None:
        return "no frozen classifier result for this seed"
    if r["test_signature"] != f["test_signature"]:
        return "another test set"
    if r["train_signature"] != f["train_signature"]:
        return "another split"
    want = None if ANY_BUDGET else DEFAULT_BUDGET.get(method)
    if want is not None and r.get("budget") != want:
        return f"budget {r.get('budget')}, not {want}"
    if r.get("classifier_id") and r["classifier_id"] != C.classifier_id(seed):
        return "made with an older frozen classifier"
    return None


def checked(method, full):
    res = load(method)
    for s in list(res):
        why = valid(method, s, res[s], full)
        if why:
            print(f"WARNING {method} seed{s} left out: {why}")
            del res[s]
    return res


def seed_row(r) -> dict:
    """OA, macro-F1 (%) and RMSE per wavelength of one seed (RMSE None if nothing is filled)."""
    per = [r["per_wl"][str(w)] for w in range(3)]
    rmse = [m.get("rmse") for m in per]
    return {"oa": [100 * m["overall_accuracy"] for m in per],
            "f1": [100 * m["macro_f1"] for m in per],
            "rmse": None if None in rmse else rmse, "params": r.get("params")}


def rows_for(key, full, timing):
    """({seed: seed_row}, ms/tree or None, {seed: validated result})."""
    t = timing.get("complete" if key == "complete" else key, {}).get("ms_per_tree")
    ms = float(np.mean(t)) if t else None
    if key == "complete":
        return {s: {"oa": [100 * r["complete"]["overall_accuracy"]] * 3,
                    "f1": [100 * r["complete"]["macro_f1"]] * 3, "rmse": None, "params": None}
                for s, r in full.items() if r.get("complete")}, ms, full
    res = checked(key, full)
    return {s: seed_row(r) for s, r in res.items()}, ms, res


def majority_vote(P: np.ndarray) -> np.ndarray:
    """P (seeds, trees, classes) -> majority class of the seeds' argmax per tree; a tie goes
    to the tied class with the higher summed probability."""
    votes = np.eye(P.shape[2])[P.argmax(2)].sum(0)               # (trees, classes)
    return np.argmax(votes * (P.shape[0] + 1) + P.sum(0), axis=1)


def load_probs(res, path):
    """The probabilities of validated result `res`, or None if the file is missing or is not
    the one that result wrote (its hash differs)."""
    if not path.exists() or not res.get("probs_sha256"):
        return None
    z = dict(np.load(path))
    if C.probs_sha256(z) != res["probs_sha256"]:
        print(f"WARNING {path} does not match its result file; not voted")
        return None
    return z


def vote_row(key, results):
    """OA / macro-F1 (%) of the majority vote of all seeds' models ({seed: validated result}),
    or None if a seed or its matching probabilities are missing."""
    if sorted(results) != sorted(C.SEEDS):
        return None
    name, arrs = ("full", ["complete"] * 3) if key == "complete" else (key, [f"wl{w}" for w in range(3)])
    z = [load_probs(r, C.probs_path(name, s)) for s, r in results.items()]
    if any(zz is None for zz in z):
        return None
    y = C.load_split(next(iter(results)))["test"][1].numpy()
    oa, f1 = [], []
    for a in arrs:
        m = C.metrics(y, majority_vote(np.stack([zz[a] for zz in z])))
        oa.append(100 * m["overall_accuracy"]); f1.append(100 * m["macro_f1"])
    return {"oa": oa, "oa_avg": float(np.mean(oa)), "f1_avg": float(np.mean(f1))}


def msd(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def summarise(key, label, group, r, ms) -> dict:
    """Table row of one method: mean and SD over seeds (RMSE only if every seed has it)."""
    seeds = sorted(r)
    oa = np.array([r[s]["oa"] for s in seeds])                 # (n_seeds, 3)
    f1 = np.array([r[s]["f1"] for s in seeds])
    has_rmse = all(r[s]["rmse"] is not None for s in seeds)
    rm = np.array([r[s]["rmse"] for s in seeds]) if has_rmse else None
    return {"key": key, "label": label, "group": group, "seeds": seeds,
            "oa": [msd(oa[:, w]) for w in range(3)], "oa_avg": msd(oa.mean(1)),
            "f1_avg": msd(f1.mean(1)),
            "rmse": msd(rm.mean(1)) if has_rmse else None,
            "rmse_wl": [msd(rm[:, w]) for w in range(3)] if has_rmse else None,
            "params": r[seeds[0]]["params"], "ms_per_tree": ms,
            "per_seed_oa_avg": oa.mean(1).tolist()}


def md_line(t, best) -> str:
    """Markdown line of row t; best = {column: keys of the bold rows}."""
    def c(m, key, nd=2):
        if m is None:
            return "--"
        s = f"{m[0]:.{nd}f} ± {m[1]:.{nd}f}"
        return f"**{s}**" if t["key"] in best.get(key, ()) else s
    v = t.get("vs_ref")
    vs = (f"{v['diff']:+.2f} ({v['wins']}/{v['n']})" if v else "")
    ms = TM.ms_cell(t)
    return (f"| {t['label']} | {len(t['seeds'])} | " + " | ".join(c(t["oa"][w], w) for w in range(3))
            + f" | {c(t['oa_avg'], 'avg')} | {c(t['f1_avg'], 'f1')} | {vote_cell(t)}"
            f" | {c(t['rmse'], 'rmse', 4)}"
            f" | {fmt_params(t['params'])} | {ms} | {vs} |")


def vote_cell(t) -> str:
    v = t.get("vote")
    return f"{v['oa_avg']:.2f}" if v else "--"


def fmt_params(p):
    if p is None:
        return "--"
    return f"{p / 1e6:.2f}M" if p >= 1e5 else f"{p / 1e3:.1f}k"


SECOND = {**{m: "min_val_feat" for m in WAVEFILL}, "remasker": "min_val_loss"}


def selection_md(full) -> list[str]:
    """WaveFill-Net and ReMasker with the reported (highest val OA) vs the lowest-val-loss
    checkpoint (also written to selection.json)."""
    out, rows = [], {}
    for key, label, _ in ROWS:
        if key not in SECOND:
            continue
        k2 = SECOND[key]
        res = {s: r for s, r in checked(key, full).items() if r.get(k2)}
        if not res:
            continue
        when = lambda d: d.get("epoch", d.get("step"))
        a = summarise(key, label, "", {s: seed_row(r) for s, r in res.items()}, None)
        b = summarise(key, label, "", {s: seed_row({"per_wl": r[k2]["per_wl"]}) for s, r in res.items()}, None)
        rows[key] = {"label": label, "seeds": sorted(res),
                     "max_val_oa": {"oa_avg": a["oa_avg"], "f1_avg": a["f1_avg"],
                                    "kept": [when(r["selection"]) for r in res.values()]},
                     "min_val_loss": {"rule": k2, "oa_avg": b["oa_avg"], "f1_avg": b["f1_avg"],
                                      "kept": [when(r[k2]) for r in res.values()]}}
    if rows:
        f = lambda m: f"{m[0]:.2f} ± {m[1]:.2f}"
        out = ["Checkpoint: highest validation OA (reported above) vs lowest validation loss "
               "(feature loss for WaveFill-Net, its own loss for ReMasker); epochs, or steps for ReMasker", "",
               "| Method | seeds | Avg OA (val OA) | Macro-F1 (val OA) | Avg OA (val loss) | "
               "Macro-F1 (val loss) | kept (val OA) | kept (val loss) |",
               "|---|---|---|---|---|---|---|---|"]
        out += [f"| {r['label']} | {len(r['seeds'])} | {f(r['max_val_oa']['oa_avg'])} | "
                f"{f(r['max_val_oa']['f1_avg'])} | {f(r['min_val_loss']['oa_avg'])} | "
                f"{f(r['min_val_loss']['f1_avg'])} | {r['max_val_oa']['kept']} | "
                f"{r['min_val_loss']['kept']} |" for r in rows.values()]
    (C.CLS_RUNS / "tables" / "selection.json").write_text(json.dumps(rows, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_dataset_arg(ap)
    ap.add_argument("--any-budget", action="store_true", help="smoke tests: skip the budget check")
    args = ap.parse_args()
    global ANY_BUDGET
    ANY_BUDGET = args.any_budget
    C.init(args.dataset, args.backbone)
    OUT = C.CLS_RUNS / "tables"
    OUT.mkdir(parents=True, exist_ok=True)
    wl = [C.SPEC.wl_names[w].replace("nm", "") for w in range(3)]
    full = load("full")                     # frozen classifiers, checked first
    for s in list(full):
        r = full[s]
        bad_budget = not ANY_BUDGET and r.get("budget") != DEFAULT_BUDGET["full"]
        if bad_budget or r.get("classifier_id") != C.classifier_id(s):
            print(f"WARNING full seed{s} left out: budget {r.get('budget')} or classifier changed")
            del full[s]
    tp = C.CLS_RUNS / "timing.json"
    timing = json.loads(tp.read_text())["methods"] if tp.exists() else {}
    ref, _, _ = rows_for(REFERENCE, full, timing)
    table = []
    for key, label, group in ROWS:
        r, ms, res = rows_for(key, full, timing)
        if not r:
            continue
        row = summarise(key, label, group, r, ms)
        row["vote"] = vote_row(key, res)
        row["ms_during_run"] = timing.get(key, {}).get("measured", "").startswith("during")
        seeds = row["seeds"]
        common = [s for s in seeds if s in ref]
        if key not in (REFERENCE, "complete") and len(common) > 1:
            a = np.array([np.mean(r[s]["oa"]) for s in common])
            b = np.array([np.mean(ref[s]["oa"]) for s in common])
            af = np.array([np.mean(r[s]["f1"]) for s in common])
            bf = np.array([np.mean(ref[s]["f1"]) for s in common])
            row["vs_ref"] = {"diff": float((a - b).mean()), "wins": int((a > b).sum()),
                             "n": len(common), "diff_f1": float((af - bf).mean())}
        table.append(row)

    # bold: best non-reference mean per column among rows with all seeds (ties all bold)
    n_seeds = max((len(t["seeds"]) for t in table), default=0)
    cand = [t for t in table if t["group"] != "References" and len(t["seeds"]) == n_seeds]
    cols = {**{w: (lambda t, w=w: t["oa"][w][0]) for w in range(3)},
            "avg": lambda t: t["oa_avg"][0], "f1": lambda t: t["f1_avg"][0]}
    best = {k: {t["key"] for t in cand if round(f(t), 2) == max(round(f(c), 2) for c in cand)}
            for k, f in cols.items()} if cand else {}
    filled = [t for t in cand if t["rmse"] is not None]         # RMSE: lowest is best
    if filled:
        low = min(round(t["rmse"][0], 4) for t in filled)
        best["rmse"] = {t["key"] for t in filled if round(t["rmse"][0], 4) == low}

    # ---- csv / json
    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "method", "n_seeds", f"oa_{wl[0]}", "sd", f"oa_{wl[1]}", "sd",
                    f"oa_{wl[2]}", "sd",
                    "oa_avg", "sd", "f1_avg", "sd", "vote_oa_avg", "vote_f1_avg", "rmse", "sd",
                    *[f"rmse_{n}" for n in wl], "params", "ms_per_tree",
                    "diff_vs_cmkan", "wins", "diff_f1_vs_cmkan"])
        for t in table:
            v = t.get("vs_ref", {})
            w.writerow([t["group"], t["label"], len(t["seeds"]),
                        *[x for c in range(3) for x in t["oa"][c]], *t["oa_avg"], *t["f1_avg"],
                        *((t["vote"]["oa_avg"], t["vote"]["f1_avg"]) if t["vote"] else (None, None)),
                        *(t["rmse"] or (None, None)),
                        *([m[0] for m in t["rmse_wl"]] if t["rmse_wl"] else [None] * 3),
                        t["params"], t["ms_per_tree"], v.get("diff"), v.get("wins"),
                        v.get("diff_f1")])
    (OUT / "comparison.json").write_text(json.dumps(table, indent=1))

    # ---- markdown
    md = [f"**{C.SPEC.label}**, {C.BACKBONE_LABELS[C.BACKBONE_KEY]} classifier, test OA (%) with one wavelength missing", "",
          f"| Method | seeds | {wl[0]} nm | {wl[1]} nm | {wl[2]} nm | Avg OA | Macro-F1 | 5-seed vote OA | RMSE | Params | ms/tree | vs CM-KAN |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    md += [md_line(t, best) for t in table]
    md += [""] + selection_md(full)
    (OUT / "comparison.md").write_text("\n".join(md) + "\n")

    # ---- latex
    pm = "\\,$\\pm$\\,"
    lines, group = [], None
    for t in table:
        if t["group"] != group:
            if group is not None:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{t['group']}}}}} \\\\")
            group = t["group"]

        def c(m, key, nd=2):
            if m is None:
                return "--"
            s = f"{m[0]:.{nd}f}{pm}{m[1]:.{nd}f}"
            return f"\\textbf{{{s}}}" if t["key"] in best.get(key, ()) else s
        v = t.get("vs_ref")
        if v:
            vs = f"{v['diff']:+.2f} ({v['wins']}/{v['n']})"
        else:
            vs = "ref." if t["key"] == REFERENCE else "--"
        ms = TM.ms_cell(t)
        n = "" if len(t["seeds"]) == len(C.SEEDS) else f" ({len(t['seeds'])} seeds)"
        lines.append(f"\\quad {t['label']}{n} & " + " & ".join(c(t["oa"][w], w) for w in range(3))
                     + f" & {c(t['oa_avg'], 'avg')} & {c(t['f1_avg'], 'f1')} & {vote_cell(t)} & "
                       f"{c(t['rmse'], 'rmse', 4)} & {fmt_params(t['params'])} & {ms} & {vs} \\\\")
    tex = (
        f"% Generated by make_tables.py from runs/{C.SPEC.name}/{C.BACKBONE_KEY}/eval/\n"
        "\\begin{table*}[htbp]\\centering\\footnotesize\n"
        f"\\caption{{Missing-wavelength tree-species classification on {C.SPEC.label}, benchmark split "
        "(958 training / 107 validation trees, re-drawn per seed, and 5261 fixed test trees). Test OA (\\%) with one wavelength missing and "
        f"macro-F1 averaged over wavelengths, mean{pm}sample SD over seeds 0--4 (wavelengths "
        "averaged within a seed first). Every method follows the same protocol: "
        "same trees, fixed training budget; checkpoint with the highest validation OA (ties: "
        "lower validation loss) for the classifiers, WaveFill-Net and ReMasker, and with the "
        "lowest validation EDM loss for DiffPuter; frozen " + C.BACKBONE + " "
        "classifier of the same seed for all imputers. Params: parameters added to the frozen "
        "classifier (imputers) or of the whole model (robust classifiers, references). Vote: "
        "average OA of the majority vote of the five seeds' models (ties: higher summed "
        "probability), as the five-model voting of Taher et al. RMSE: "
        "root-mean-square error of the filled values of the missing wavelength (normalised "
        "[0, 1] units, over all points of every test tree, wavelengths averaged within a seed), "
        "against the prepared data, which already contains values filled during preprocessing; "
        "-- for methods that fill nothing; lowest is best. ms/tree: "
        "end-to-end time to classify one tree with a wavelength missing (fill + classifier; "
        "timing.py, batches of 32 trees, all methods timed on the same idle machine; "
        "*: HyperImpute's time, recorded during the run because it fits and fills in one "
        "call, so it includes fitting). Last "
        "column: difference in average OA to WaveFill-Net (CM-KAN), seeds where the method is "
        "better. Bold: best non-reference value per "
        f"column.}}\n\\label{{tab:benchmark_{C.SPEC.name}}}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n"
        f"Method & {wl[0]}\\,nm & {wl[1]}\\,nm & {wl[2]}\\,nm & Avg OA & Macro-F1 & Vote & RMSE & Params & ms/tree & "
        "$\\Delta$ vs CM-KAN \\\\\n\\midrule\n" + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n")
    (OUT / "comparison.tex").write_text(tex)
    print("\n".join(md))
    print(f"\nwrote {OUT}/comparison.{{csv,json,md,tex}}")


if __name__ == "__main__":
    main()
