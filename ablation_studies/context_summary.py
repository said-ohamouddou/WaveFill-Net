#!/usr/bin/env python3
"""Context ablation summary (PTv2, both datasets): FastKAN, CM-FastKAN without the tree
context (cmkan_noctx, same width as CM-FastKAN) and CM-FastKAN (cmkan).

  context effect          = CM-FastKAN - CM-FastKAN without context
  factorisation effect    = CM-FastKAN without context - FastKAN
                            (factorised edge functions and the wider layer it allows)

Per method: OA per missing wavelength, Avg OA mean +- SD over seeds, macro-F1, RMSE.
Effects: mean difference in Avg OA over the seeds both runs have.
Writes ablation_studies/results/context.json and tab_context.tex.

    python -m ablation_studies.context_summary
"""
import json
from pathlib import Path

from ablation_studies.objective_summary import DATASETS, load, summarise

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ablation_studies" / "results"
RUNS = {"fastkan": "FastKAN", "cmkan_noctx": "CM-FastKAN without context", "cmkan": "CM-FastKAN"}
TESTS = {"context": ("cmkan", "cmkan_noctx"), "factorisation": ("cmkan_noctx", "fastkan")}


def paired(res, a, b):
    """Mean difference a - b over the seeds both runs have."""
    s = sorted(set(res[a]["seeds"]) & set(res[b]["seeds"]))
    x = [res[a]["oa_seed"][res[a]["seeds"].index(k)] for k in s]
    y = [res[b]["oa_seed"][res[b]["seeds"].index(k)] for k in s]
    diff = sum(u - v for u, v in zip(x, y)) / len(s) if s else None
    return {"diff": diff, "seeds": s}


def main():
    res = {}
    for ds, (dlab, wls) in DATASETS.items():
        runs = {n: load(ds, n) for n in RUNS}
        if not all(runs.values()):
            print(f"{dlab}: results missing ({', '.join(n for n, r in runs.items() if not r)})")
            continue
        res[ds] = {n: summarise(r) for n, r in runs.items()}
        res[ds]["tests"] = {t: paired(res[ds], a, b) for t, (a, b) in TESTS.items()}
        print(f"\n{dlab} (PTv2)")
        print(f"{'Imputer':28s} " + " ".join(f"{w:>6s}" for w in wls) + "  Avg OA        F1     RMSE")
        for n, lab in RUNS.items():
            r = res[ds][n]
            sd = f"{r['oa'][1]:.2f}" if r["oa"][1] is not None else "-"
            print(f"{lab:28s} " + " ".join(f"{x:6.2f}" for x in r["oa_wl"])
                  + f"  {r['oa'][0]:.2f}±{sd:5s} {r['f1']:6.2f}  {r['rmse']:.4f}")
        for t, v in res[ds]["tests"].items():
            print(f"  {t} effect: {v['diff']:+.2f} points (seeds {v['seeds']})")
    OUT.mkdir(exist_ok=True)
    (OUT / "context.json").write_text(json.dumps(res, indent=1))
    (OUT / "tab_context.tex").write_text(latex(res))
    print(f"\nwrote {OUT / 'context.json'} and {OUT / 'tab_context.tex'}")


def latex(res):
    """Rows: imputer; columns per dataset: Avg OA +- SD, macro-F1, RMSE; effects below."""
    L = [r"\begin{table}[tbp]", r"\centering", r"\renewcommand{\baselinestretch}{1}\footnotesize",
         r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Context ablation (PTv2): Avg OA and macro-F1 (\%), mean over 5 seeds, and RMSE. "
         r"Context: CM-FastKAN minus CM-FastKAN without context; factorisation: CM-FastKAN without "
         r"context minus FastKAN (mean difference in Avg OA, points).}",
         r"\label{tab:context}",
         r"\begin{tabular}{@{}l" + "rrr" * len(res) + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DATASETS[d][0]}}}" for d in res) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(res))),
         "Imputer & " + " & ".join(["Avg OA", "F1", "RMSE"] * len(res)) + r" \\", r"\midrule"]
    for n, lab in RUNS.items():
        cells = []
        for d in res:
            r = res[d][n]
            sd = rf"\,$\pm$\,{r['oa'][1]:.2f}" if r["oa"][1] is not None else ""
            cells += [f"{r['oa'][0]:.2f}{sd}", f"{r['f1']:.2f}", f"{r['rmse']:.4f}"]
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    for t in TESTS:
        cells = [rf"\multicolumn{{3}}{{c}}{{{res[d]['tests'][t]['diff']:+.2f}}}"
                 for d in res]
        L.append(f"{t.capitalize()} effect & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
