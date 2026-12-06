"""The package layout: every entry point runs with `python -m` from the repository root,
and no module edits sys.path (except DiffPuter's own code, which is not a package)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import ROOT

PY = sys.executable
_ENVS = Path(os.environ.get("CONDA_EXE", "conda")).resolve().parents[1] / "envs"
HYP_PY = os.environ.get("HYP_PY", str(_ENVS / "hyperimpute" / "bin" / "python"))
HYP = ["env", "PYTHONNOUSERSITE=1", HYP_PY, "-s"]
MODULES = ["wavefill_net.train", "baselines.classical_fill", "baselines.remasker",
           "baselines.robust_classifiers", "train_classifiers",
           "baselines.diffputer_fill"]
SKIP = ("tests", "third_party", "runs", "data", "models")


@pytest.mark.parametrize("mod", MODULES)
def test_help_runs(mod):
    r = subprocess.run([PY, "-m", mod, "--help"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_hyperimpute_env_imports():
    if not Path(HYP_PY).exists():
        pytest.skip("hyperimpute environment not found (set HYP_PY)")
    r = subprocess.run(HYP + ["-m", "baselines.hyperimpute_fill", "--help"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_no_path_hacks():
    bad = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if rel.parts[0] in SKIP or "third_party" in rel.parts:
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if "sys.path.insert" in line and rel.as_posix() != "baselines/diffputer_fill.py":
                bad.append(f"{rel}:{i}")
    assert not bad, bad


def test_robust_methods():
    import train_classifiers
    from baselines import robust_classifiers
    assert set(train_classifiers.METHODS) == {"full", "retrained"}
    assert set(robust_classifiers.METHODS) == {"moddrop", "dgd"}
    assert robust_classifiers.DGD_WEIGHT == 5.0
