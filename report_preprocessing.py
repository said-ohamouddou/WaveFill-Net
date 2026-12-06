#!/usr/bin/env python3
"""Share of prepared spectral values that were measured (native), copied from the
nearest voxel (neighbour) or set to the median, from the data_prep/ metadata. All
methods are scored against these values, so this shows how much of the reference was
itself filled.

    python report_preprocessing.py --dataset helials
"""
from __future__ import annotations

import argparse
import csv
import json

import common as C
import datasets as D

HELIALS_ATTRS = ["intensity", "amplitude", "reflectance", "deviation"]
HELIALS_WLS = ["1550nm", "905nm", "532nm"]
TITAN_WLS = ["1550nm", "1064nm", "532nm"]          # index order of the metadata lists


def fill_shares(dataset: str) -> list[dict]:
    """Per (channel, wavelength): native / neighbour / median shares of voxels (sum 1)."""
    if dataset == "helials":
        cov = json.loads((D.DATA / "helials" / "npy_benchmark" / "metadata.json")
                         .read_text())["config"]["coverage_summary"]
        return [{"channel": a, "wavelength": w,
                 "native": cov["native_captor"][a][w]["fraction"],
                 "neighbour": cov["nn_filled_within_20cm"][a][w]["fraction"],
                 "median": cov["global_median_fallback"][f"{a}_{w[:-2]}"]["fraction"]}
                for a in HELIALS_ATTRS for w in HELIALS_WLS]
    if dataset == "titan":
        cov = json.loads((D.DATA / "titan" / "npy" / "metadata.json")
                         .read_text())["summary"]["coverage_share_per_channel"]
        return [{"channel": "intensity", "wavelength": w, "native": cov["native"][i],
                 "neighbour": cov["nn"][i], "median": cov["median"][i]}
                for i, w in enumerate(TITAN_WLS)]
    raise ValueError(f"unknown dataset {dataset!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_dataset_arg(ap)
    args = ap.parse_args()
    C.init(args.dataset, args.backbone)
    rows = fill_shares(args.dataset)
    out = C.RUNS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["native", "neighbour", "median"]
    with open(out / "preprocessing_fill.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "wavelength", *[f"{k}_pct" for k in keys]])
        for r in rows:
            w.writerow([r["channel"], r["wavelength"], *[round(100 * r[k], 1) for k in keys]])
    md = [f"**{C.SPEC.label}**, origin of the prepared spectral values (% of voxels)", "",
          "| Channel | Wavelength | Measured | From neighbour | Median |", "|---|---|---|---|---|"]
    md += [f"| {r['channel']} | {r['wavelength'].replace('nm', ' nm')} | "
           + " | ".join(f"{100 * r[k]:.1f}" for k in keys) + " |" for r in rows]
    (out / "preprocessing_fill.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out}/preprocessing_fill.{{md,csv}}")


if __name__ == "__main__":
    main()
