"""HeliALS and Optech Titan: the same 6326 trees, with different per-point layouts.

  HeliALS (16): xyz, 4 attributes x 3 wavelengths (interleaved 1550/905/532 nm), return number
  Titan (7):    xyz, 1 intensity x 3 wavelengths (1550/1064/532 nm), return number

Both are cached in the row order of splits/benchmark_split.csv, so tree i is the same
physical tree in both datasets. The test set is fixed; train / val change with the seed.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"
SPLIT_CSV = REPO / "splits" / "benchmark_split.csv"
SOURCE_CSV = DATA / "training-and-test-segments-with-species.csv"
SPLITS = ("train", "val", "test")
CACHED = ("pool", "test")
VAL_FRACTION, VAL_SEED0 = 0.10, 42          # 90 / 10 as Taher et al.; seed s -> random_state 42 + s
EXPECTED_SIZES = {"train": 958, "val": 107, "test": 5261}
SPECIES = ["Pine", "Spruce", "Birch", "Maple", "Aspen", "Rowan", "Oak", "Linden", "Alder"]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    label: str
    input_dim: int
    wl_names: dict
    wavelength_channels: dict          # missing wavelength -> its feature columns
    return_dim: int                    # column of the return number
    npy_dir: Path
    h5_path: Path

    @property
    def spectral(self) -> list[int]:
        return sorted(c for ch in self.wavelength_channels.values() for c in ch)

    @property
    def ch_per_wl(self) -> int:
        return len(self.wavelength_channels[0])

    @property
    def n_visible(self) -> int:
        return 2 * self.ch_per_wl

    @property
    def imputer_cols(self) -> list[int]:
        """Columns every imputer may see: xyz + all spectral (the missing ones hidden)."""
        return [0, 1, 2] + self.spectral

    def visible_missing(self, wl: int) -> tuple[list[int], list[int]]:
        miss = self.wavelength_channels[wl]
        return [c for c in self.spectral if c not in miss], miss

    def kept_channels(self, wl: int | None) -> list[int]:
        drop = set(self.wavelength_channels[wl]) if wl is not None else set()
        return [c for c in range(self.input_dim) if c not in drop]


DATASETS = {
    "helials": DatasetSpec(
        "helials", "HeliALS", 16, {0: "1550nm", 1: "905nm", 2: "532nm"},
        {0: [3, 6, 9, 12], 1: [4, 7, 10, 13], 2: [5, 8, 11, 14]}, 15,
        DATA / "helials" / "npy_benchmark", DATA / "helials" / "benchmark_split.h5"),
    "titan": DatasetSpec(
        "titan", "Optech Titan", 7, {0: "1550nm", 1: "1064nm", 2: "532nm"},
        {0: [3], 1: [4], 2: [5]}, 6,
        DATA / "titan" / "npy", DATA / "titan" / "benchmark_split.h5"),
}


def signature(a: np.ndarray) -> str:
    """Short content hash of an array (shape + bytes)."""
    h = hashlib.sha256()
    h.update(np.array(a.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def read_split() -> list[dict]:
    """Rows of splits/benchmark_split.csv in cache order."""
    with open(SPLIT_CSV) as f:
        return list(csv.DictReader(f))


def build_h5(spec: DatasetSpec) -> Path:
    """Caches the .npy trees as 'pool' (non-test) and 'test', in CSV order."""
    rows = read_split()
    spec.h5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = spec.h5_path.with_suffix(".partial")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("classes", data=np.array(SPECIES, dtype="S"))
        f.attrs["input_dim"] = spec.input_dim
        f.attrs["split_csv"] = SPLIT_CSV.name
        f.attrs["source"] = _source_id(spec)
        for s in CACHED:
            sel = [r for r in rows if r["set"] == s]
            missing = [r["segment"] for r in sel if not (spec.npy_dir / f"{r['segment']}.npy").exists()]
            if missing:
                raise FileNotFoundError(f"{spec.name}: {len(missing)} {s} trees have no .npy "
                                        f"in {spec.npy_dir} (e.g. {missing[:3]})")
            pcs = np.stack([np.load(spec.npy_dir / f"{r['segment']}.npy").astype(np.float32)
                            for r in sel])
            assert pcs.shape[1:] == (1024, spec.input_dim), pcs.shape
            g = f.create_group(s)
            g.create_dataset("point_clouds", data=pcs)
            g.create_dataset("labels", data=np.array([int(r["label"]) for r in sel], np.int64))
            g.create_dataset("segment_ids", data=np.array([r["segment"] for r in sel], dtype="S"))
            print(f"[{spec.name}] {s}: {len(sel)} trees")
    tmp.rename(spec.h5_path)
    return spec.h5_path


def seed_indices(seed: int) -> dict[str, np.ndarray]:
    """Row indices into the cached 'pool' (train, val) and 'test' arrays for one seed."""
    rows = read_split()
    col = f"split_seed{seed}"
    if col not in rows[0]:
        raise KeyError(f"{SPLIT_CSV.name} has no {col}; rerun make_split.py --seeds ...")
    pool = [r for r in rows if r["set"] == "pool"]
    out = {s: np.array([i for i, r in enumerate(pool) if r[col] == s]) for s in ("train", "val")}
    out["test"] = np.arange(sum(r["set"] == "test" for r in rows))
    for s in SPLITS:
        assert len(out[s]) == EXPECTED_SIZES[s], f"seed {seed} {s}: {len(out[s])} trees"
    return out


def _source_id(spec: DatasetSpec) -> str:
    """Identifies the prepared trees: their folder and its metadata.json contents."""
    meta = spec.npy_dir / "metadata.json"
    digest = hashlib.sha256(meta.read_bytes()).hexdigest()[:16] if meta.exists() else "none"
    return f"{spec.npy_dir.resolve()}:{digest}"


def load_cache(spec: DatasetSpec) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{'pool'|'test': (X, y)}; rebuilt if the tree list or the prepared trees changed."""
    if spec.h5_path.exists():
        rows = read_split()
        with h5py.File(spec.h5_path, "r") as f:
            stale = (any(s not in f for s in CACHED)
                     or f.attrs.get("source") != _source_id(spec)
                     or any([x.decode() for x in f[s]["segment_ids"][:]]
                            != [r["segment"] for r in rows if r["set"] == s] for s in CACHED))
        if stale:
            print(f"[{spec.name}] cache {spec.h5_path.name} is stale, rebuilding")
            spec.h5_path.unlink()
    if not spec.h5_path.exists():
        build_h5(spec)
    with h5py.File(spec.h5_path, "r") as f:
        return {s: (f[s]["point_clouds"][:].astype(np.float32), f[s]["labels"][:].astype(np.int64))
                for s in CACHED}


def load_arrays(spec: DatasetSpec, seed: int, cache=None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{'train'|'val'|'test': (X, y)} for one seed."""
    cache = cache or load_cache(spec)
    idx = seed_indices(seed)
    (Xp, yp), test = cache["pool"], cache["test"]
    return {"train": (Xp[idx["train"]], yp[idx["train"]]),
            "val": (Xp[idx["val"]], yp[idx["val"]]), "test": test}

