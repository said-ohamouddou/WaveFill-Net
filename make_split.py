#!/usr/bin/env python3
"""Writes splits/benchmark_split.csv: 5261 fixed test trees (flag 1 of arXiv 2504.14337)
and, per seed s, a stratified 90 / 10 (958 / 107) train / val split of the rest
(random_state 42 + s, column split_seed<s>).
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
from sklearn.model_selection import train_test_split

import datasets as D


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    with open(D.SOURCE_CSV) as f:
        rows = list(csv.DictReader(f))
    seg = [f"{r['test_site_name']}_{r['segment_id']}" for r in rows]
    lab = np.array([int(r["species_code"]) - 1 for r in rows])
    flag = np.array([int(r["test_set_flag"]) for r in rows])
    pool, te = np.where(flag == 0)[0], np.where(flag == 1)[0]
    split = {}
    for s in seeds:
        _, va = train_test_split(pool, test_size=D.VAL_FRACTION, stratify=lab[pool],
                                 random_state=D.VAL_SEED0 + s)
        split[s] = set(va.tolist())
    D.SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(D.SPLIT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["segment", "species_code", "label", "set"] + [f"split_seed{s}" for s in seeds])
        for i in np.concatenate([pool, te]):
            st = "pool" if flag[i] == 0 else "test"
            w.writerow([seg[i], int(lab[i]) + 1, int(lab[i]), st]
                       + [("val" if i in split[s] else "train") if st == "pool" else "test"
                          for s in seeds])
    for s in seeds:
        others = [len(split[s] & split[t]) for t in seeds if t != s]
        print(f"seed {s}: {D.EXPECTED_SIZES['train']} train / {len(split[s])} val / 5261 test; "
              f"val trees shared with other seeds: {others}")
    print("->", D.SPLIT_CSV)


if __name__ == "__main__":
    main()
