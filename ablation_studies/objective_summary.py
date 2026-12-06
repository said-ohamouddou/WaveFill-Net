#!/usr/bin/env python3
"""Objective ablation summary: CM-KAN with the feature loss (main run, `cmkan`) vs the
reconstruction loss (`cmkan_recon`), PTv2, both datasets.

Prints a table and writes ablation_studies/results/objective.json and tab_objective.tex.
OA and macro-F1 are averaged over the three missing wavelengths, then over seeds
(mean +- sample SD); RMSE is the error of the filled channels. diff is the mean difference
in average OA (feature minus reconstruction loss) over the seeds both runs have.

    python -m ablation_studies.objective_summary
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ablation_studies" / "results"
DATASETS = {"helials": ("HeliALS", ["1550", "905", "532"]),
            "titan": ("Optech Titan", ["1550", "1064", "532"])}
RUNS = {"cmkan": "Feature loss (ours)", "cmkan_recon": "Reconstruction loss (MSE)"}


def load(ds, name):
    """{seed: per_wl results} for runs/<ds>/ptv2/eval/<name>/seed<s>.json."""
    d = ROOT / "runs" / ds / "ptv2" / "eval" / name
    return {int(p.stem[4:]): json.loads(p.read_text())["per_wl"] for p in sorted(d.glob("seed[0-9].json"))}


def summarise(per_seed):
    avg = lambda w, k: sum(w[str(i)][k] for i in range(3)) / 3
    seeds = sorted(per_seed)
    oa = [100 * avg(per_seed[s], "overall_accuracy") for s in seeds]
    return {"seeds": seeds,
            "oa_wl": [st.mean(100 * per_seed[s][str(i)]["overall_accuracy"] for s in seeds) for i in range(3)],
            "oa_seed": oa,
            "oa": (st.mean(oa), st.stdev(oa) if len(oa) > 1 else None),
            "f1": st.mean(100 * avg(per_seed[s], "macro_f1") for s in seeds),
            "rmse": st.mean(avg(per_seed[s], "rmse") for s in seeds)}


def main():
    res = {}
    for ds, (dlab, wls) in DATASETS.items():
        runs = {n: load(ds, n) for n in RUNS}
        if not all(runs.values()):
            print(f"{dlab}: results missing ({', '.join(n for n, r in runs.items() if not r)})")
            continue
        res[ds] = {n: summarise(r) for n, r in runs.items()}
        common = sorted(set(runs["cmkan"]) & set(runs["cmkan_recon"]))
        a = [res[ds]["cmkan"]["oa_seed"][res[ds]["cmkan"]["seeds"].index(s)] for s in common]
        b = [res[ds]["cmkan_recon"]["oa_seed"][res[ds]["cmkan_recon"]["seeds"].index(s)] for s in common]
        res[ds]["diff"] = sum(x - y for x, y in zip(a, b)) / len(common) if common else None
        res[ds]["paired_seeds"] = common
        print(f"\n{dlab} (PTv2; paired seeds {common}; difference = {res[ds]['diff']})")
        print(f"{'Training loss':28s} " + " ".join(f"{w:>6s}" for w in wls) + "  Avg OA        F1     RMSE")
        for n, lab in RUNS.items():
            r = res[ds][n]
            sd = f"{r['oa'][1]:.2f}" if r["oa"][1] is not None else "-"
            print(f"{lab:28s} " + " ".join(f"{x:6.2f}" for x in r["oa_wl"])
                  + f"  {r['oa'][0]:.2f}±{sd:5s} {r['f1']:6.2f}  {r['rmse']:.4f}")
    OUT.mkdir(exist_ok=True)
    (OUT / "objective.json").write_text(json.dumps(res, indent=1))
    (OUT / "tab_objective.tex").write_text(latex(res))
    print(f"\nwrote {OUT / 'objective.json'} and {OUT / 'tab_objective.tex'}")


def latex(res):
    """Rows: training loss; columns per dataset: Avg OA +- SD, macro-F1, RMSE; mean difference below."""
    L = [r"\begin{table}[tbp]", r"\centering", r"\renewcommand{\baselinestretch}{1}\footnotesize",
         r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Objective ablation (CM-KAN, PTv2, 5 seeds): the same imputer trained with the "
         r"feature loss through the frozen classifier or with the reconstruction loss (MSE of the "
         r"missing channels). Avg OA and macro-F1 (\%) are averaged over the three missing "
         r"wavelengths; RMSE is the error of the filled channels; difference: feature minus reconstruction loss, Avg OA (points).}",
         r"\label{tab:objective}",
         r"\begin{tabular}{@{}l" + "rrr" * len(res) + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{DATASETS[d][0]}}}" for d in res) + r" \\",
         " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(res))),
         "Training loss & " + " & ".join(["Avg OA", "F1", "RMSE"] * len(res)) + r" \\", r"\midrule"]
    for n, lab in RUNS.items():
        cells = []
        for d in res:
            r = res[d][n]
            sd = rf"\,$\pm$\,{r['oa'][1]:.2f}" if r["oa"][1] is not None else ""
            cells += [f"{r['oa'][0]:.2f}{sd}", f"{r['f1']:.2f}", f"{r['rmse']:.4f}"]
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule",
          "Difference (Avg OA) & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{fmt_d(res[d]['diff'])}}}" for d in res) + r" \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def fmt_d(d):
    return "--" if d is None else f"${d:+.2f}$"


if __name__ == "__main__":
    main()
