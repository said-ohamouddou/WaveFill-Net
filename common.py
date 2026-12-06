"""Protocol shared by every experiment.

Call init(dataset, backbone) first. Results go to RUNS = runs/<dataset>/ (shared by all
backbones) and CLS_RUNS = runs/<dataset>/<backbone>/ (anything that uses a classifier);
the root can be overridden with BENCH_RUNS. Seed s means train / val split s, torch seed s
and, for every method that uses one, frozen classifier seed s.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

REPO = Path(__file__).resolve().parent

import datasets as D                                                    # noqa: E402
from classifier import HeliALSClassifier                                # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
NUM_CLASSES = 9
BACKBONES = {"ptv2": "PointTransformerV2", "dgcnn": "DGCNN", "pointnet": "PointNet"}
BACKBONE_LABELS = {"ptv2": "PTv2", "dgcnn": "DGCNN", "pointnet": "PointNet"}
BACKBONE = BACKBONES["ptv2"]        # set by init()
WARMUP_BATCHES = 2
EVAL_BATCH = 32                     # trees per batch at test time, every method

# Classifier-sized models (Full, Retrained, ModDrop, DGD student).
CLS_RECIPE = dict(epochs=200, warmup=10, lr=1e-3, weight_decay=5e-2, grad_clip=1.0,
                  label_smoothing=0.1, batch_size=16, amp=True, logit_adjust_tau=1.0)
# tau = 1 (theoretical value, fixed a priori): without logit adjustment the rare species
# are never predicted (e.g. Oak, 11 training trees).
# WaveFill-Net imputers: trained on the feature loss only (feat_loss; no labels).
IMP_RECIPE = dict(epochs=100, warmup=10, lr=2e-4, weight_decay=1e-4, grad_clip=5.0,
                  batch_size=16, loss="feat")
# Results are used only if made with the default budget (have_eval, make_tables).
REMASKER_STEPS, DIFFPUTER_STEPS = 30_000, 50_000
REMASKER_VAL_EVERY = 1000          # steps between validation losses
DIFFPUTER_VAL_EVERY = 20           # epochs between validation losses (about 5,000 steps)
# Checkpoint rules (recorded in every budget, so results of different rules never mix):
#   OA_SELECT  classifiers, WaveFill-Net, ReMasker: highest val OA, ties -> lower val loss
#   SELECT     DiffPuter, and the second checkpoint of WaveFill-Net / ReMasker: lowest val loss
OA_SELECT = "max_val_oa"
SELECT = "min_val_loss"

SPEC: D.DatasetSpec = None          # set by init()
RUNS: Path = None
CLS_RUNS: Path = None
BACKBONE_KEY = "ptv2"
_TEST_SIG: str | None = None


def init(dataset: str, backbone: str = "ptv2") -> D.DatasetSpec:
    global SPEC, RUNS, CLS_RUNS, BACKBONE, BACKBONE_KEY, _TEST_SIG
    SPEC = D.DATASETS[dataset]
    BACKBONE_KEY, BACKBONE = backbone, BACKBONES[backbone]
    root = Path(os.environ.get("BENCH_RUNS", REPO / "runs"))
    RUNS = root / dataset
    CLS_RUNS = RUNS / backbone
    _TEST_SIG = None
    return SPEC


def add_dataset_arg(p: argparse.ArgumentParser):
    p.add_argument("--dataset", required=True, choices=list(D.DATASETS))
    p.add_argument("--backbone", default="ptv2", choices=list(BACKBONES),
                   help="classifier backbone (default ptv2)")


def add_run_args(p: argparse.ArgumentParser) -> None:
    """--dataset, --seeds, --tag and --force, shared by every trainer."""
    add_dataset_arg(p)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--tag", default="", help="suffix for a non-standard run (e.g. smoke)")
    p.add_argument("--force", action="store_true", help="retrain, ignoring saved runs")


def parse_seeds(s: str) -> list[int]:
    return [int(x) for x in s.split(",")]


def run_name(method: str, tag: str) -> str:
    """The run folder / result name: the method, plus _<tag> for a non-standard run."""
    return method + (f"_{tag}" if tag else "")


def reuse_finished(ckpt: Path, device, **expected) -> dict | None:
    """Checkpoint of a finished run, or None. Exits if it is unfinished or differs in any
    `expected` field, rather than reusing it silently."""
    if not ckpt.exists():
        return None
    st = torch.load(ckpt, map_location=device, weights_only=False)
    if not st.get("completed"):
        sys.exit(f"{ckpt} is from an unfinished run; use --force")
    for k, v in expected.items():
        if st.get(k) != v:
            sys.exit(f"{ckpt} belongs to another run ({k}: {st.get(k)}, not {v}); use --force")
    return st


def env_info() -> dict:
    """Software and GPU versions, stored in every result file."""
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


# ------------------------------------------------------------------ data
signature = D.signature


_CACHE: dict = {}                   # dataset name -> its cached trees


def load_split(seed: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{'train'|'val'|'test': (X (n, 1024, F) float32, y (n,) int64)} on the CPU."""
    if SPEC.name not in _CACHE:
        _CACHE[SPEC.name] = D.load_cache(SPEC)
    arr = D.load_arrays(SPEC, seed, _CACHE[SPEC.name])
    return {k: (torch.from_numpy(X), torch.from_numpy(y)) for k, (X, y) in arr.items()}


def test_signature(data) -> str:
    global _TEST_SIG
    if _TEST_SIG is None:
        _TEST_SIG = signature(data["test"][0].numpy())
    return _TEST_SIG


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PaperAugmenter:
    """Augmentation of the original paper: per-tree scale / shift and per-point jitter of
    coordinates and spectral channels; the return number is left unchanged."""

    def __call__(self, pc: torch.Tensor) -> torch.Tensor:
        B, dev, rn = pc.shape[0], pc.device, SPEC.return_dim
        xyz, attrs, ret = pc[..., :3], pc[..., 3:rn], pc[..., rn:rn + 1]
        xyz = xyz * torch.empty(B, 1, 1, device=dev).uniform_(0.9, 1.1)
        xyz = xyz + torch.empty(B, 1, 3, device=dev).uniform_(-0.03, 0.03)
        xyz = xyz + (torch.randn_like(xyz) * 0.005).clamp_(-0.02, 0.02)
        attrs = attrs * torch.empty(B, 1, attrs.shape[-1], device=dev).uniform_(0.95, 1.05)
        attrs = attrs + (torch.randn_like(attrs) * 0.005).clamp_(-0.02, 0.02)
        return torch.cat([xyz, attrs, ret], -1)


# ------------------------------------------------------------------ optimisation
class LogitAdjustedCE(torch.nn.Module):
    """Logit-adjusted cross-entropy (Menon et al., 2021): training logits are shifted by
    tau * log(training class prior); test logits are unchanged. tau = 0 is plain CE."""

    def __init__(self, train_labels: torch.Tensor, tau: float, label_smoothing: float):
        super().__init__()
        prior = torch.bincount(train_labels, minlength=NUM_CLASSES).float()
        prior = (prior + 1e-3) / prior.sum()
        self.register_buffer("shift", tau * prior.log())
        self.ce = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits, y):
        return self.ce(logits.float() + self.shift, y)



def build_optimizer(model, lr, weight_decay) -> AdamW:
    """AdamW, no weight decay on biases and norm parameters."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return AdamW([{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.999))


def cosine_warmup(opt, epochs, warmup, min_ratio=0.01) -> LambdaLR:
    def f(ep):
        if ep < warmup:
            return (ep + 1) / max(1, warmup)
        t = (ep - warmup) / max(1, epochs - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return LambdaLR(opt, f)


# ------------------------------------------------------------------ models
def make_classifier(input_dim: int | None = None) -> torch.nn.Module:
    cfg = SimpleNamespace(num_classes=NUM_CLASSES, input_dim=input_dim or SPEC.input_dim,
                          smooth=CLS_RECIPE["label_smoothing"], backbone=BACKBONE)
    return HeliALSClassifier(cfg)


def frozen_classifier_path(seed: int) -> Path:
    return CLS_RUNS / "full" / f"seed{seed}" / "model.pt"


def classifier_id(seed: int) -> str | None:
    """Content hash of frozen classifier seed s; recorded by every method that uses it."""
    p = frozen_classifier_path(seed)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def load_frozen_classifier(seed: int, device) -> torch.nn.Module:
    """Frozen classifier seed s (eval mode, no gradients); refuses one trained on other trees."""
    p = frozen_classifier_path(seed)
    if not p.exists():
        sys.exit(f"{p} missing: train the frozen classifiers first "
                 f"(train_classifiers.py --dataset {SPEC.name} --method full)")
    st = torch.load(p, map_location=device, weights_only=False)
    train_sig = signature(load_split(seed)["train"][0].numpy())
    if st.get("seed") != seed or st.get("train_signature") != train_sig:
        sys.exit(f"{p} was not trained on split {seed}; retrain it")
    m = make_classifier().to(device)
    m.load_state_dict(st["model_state"])
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ loss and selection
def feat_loss(clf, filled: torch.Tensor, complete: torch.Tensor) -> torch.Tensor:
    """MSE between frozen-classifier features of the filled and complete tree, divided by
    the feature variance so the scale is backbone-independent. Gradients reach the imputer
    through the frozen backbone."""
    f_fill = clf.backbone.forward_features(filled)
    with torch.no_grad():
        f_comp = clf.backbone.forward_features(complete)
    return torch.nn.functional.mse_loss(f_fill, f_comp) / (f_comp.var() + 1e-6)


class fixed_rng:
    """Runs the block with fixed random numbers and restores the RNG state afterwards, so a
    random validation loss is the same at every checkpoint and leaves training unchanged."""

    def __init__(self, seed: int = 12345):
        self.seed = seed

    def __enter__(self):
        self._fork = torch.random.fork_rng(devices=list(range(torch.cuda.device_count())))
        self._fork.__enter__()
        torch.manual_seed(self.seed)
        return self

    def __exit__(self, *exc):
        return self._fork.__exit__(*exc)


class BestTracker:
    """Weights of the best validation checkpoint: lowest score by default (SELECT), or
    highest with maximize=True (OA_SELECT), where ties go to the lower `tie` value.
    Otherwise the first one wins a tie."""

    def __init__(self, state: dict | None = None, maximize: bool = False):
        self.maximize = maximize
        self.score = -math.inf if maximize else math.inf
        self.tie, self.step, self.weights = math.inf, -1, None
        if state:
            self.maximize = state.get("maximize", False)
            self.score, self.step, self.weights = state["score"], state["step"], state["weights"]
            self.tie = state.get("tie", math.inf)

    def update(self, score: float, step: int, model: torch.nn.Module,
               tie: float = math.inf) -> bool:
        if self.maximize:
            better = score > self.score or (score == self.score and tie < self.tie)
        else:
            better = score < self.score
        if better:
            self.score, self.tie, self.step = float(score), float(tie), step
            self.weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return better

    def state(self) -> dict:
        return {"score": self.score, "tie": self.tie, "step": self.step,
                "weights": self.weights, "maximize": self.maximize}


# ------------------------------------------------------------------ eval
def metrics(y, pred) -> dict:
    _, r, f1, _ = precision_recall_fscore_support(y, pred, labels=list(range(NUM_CLASSES)),
                                                  zero_division=0)
    return {"overall_accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1.mean()),
            "macro_recall": float(r.mean()), "per_class_recall": r.tolist(),
            "per_class_f1": f1.tolist(),
            "confusion_matrix": confusion_matrix(y, pred,
                                                 labels=list(range(NUM_CLASSES))).tolist()}


class Timer:
    """GPU-synchronised time per tree, skipping the first WARMUP_BATCHES calls.
    Usage: with timer.batch(n_trees): ..."""

    def __init__(self, cuda: bool = True):
        self.cuda, self.calls, self.total, self.n_timed, self._n = cuda, 0, 0.0, 0, 0

    def batch(self, n: int):
        self._n = n
        return self

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.cuda:
            torch.cuda.synchronize()
        if self.calls >= WARMUP_BATCHES:
            self.total += time.perf_counter() - self.t0
            self.n_timed += self._n
        self.calls += 1

    def ms_per_tree(self) -> float:
        return 1000 * self.total / max(self.n_timed, 1)


@torch.no_grad()
def classify(model, X: torch.Tensor, device, bs: int = 32) -> np.ndarray:
    model.eval()
    out = [model(X[i:i + bs].to(device, non_blocking=True)).argmax(-1).cpu()
           for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


def eval_path(method: str, seed: int) -> Path:
    return CLS_RUNS / "eval" / method / f"seed{seed}.json"


def probs_path(method: str, seed: int) -> Path:
    """Test-set class probabilities of a result (wl0..wl2, complete), for the seed vote."""
    return CLS_RUNS / "eval" / method / f"seed{seed}_probs.npz"


def metrics_probs(y, probs: np.ndarray) -> dict:
    """metrics() of the argmax of probs (n, classes); write_eval saves probs separately."""
    return {**metrics(y, probs.argmax(1)), "_probs": probs}


def probs_sha256(probs: dict) -> str:
    """Hash of saved test probabilities; stored in the result file so a vote only uses the
    probabilities of that exact result."""
    h = hashlib.sha256()
    for k in sorted(probs):
        h.update(k.encode()); h.update(np.ascontiguousarray(probs[k], np.float32).tobytes())
    return h.hexdigest()


def _pop_probs(o):
    """Removes every '_probs' entry from nested dicts (in place); returns the top-level one."""
    if not isinstance(o, dict):
        return None
    for v in o.values():
        _pop_probs(v)
    return o.pop("_probs", None)


def have_eval(method: str, seed: int, budget: dict) -> bool:
    """True if the result exists for this budget and these training trees; exits if it
    exists for others, rather than reusing or overwriting it."""
    p = eval_path(method, seed)
    if not p.exists():
        return False
    res = json.loads(p.read_text())
    old = res.get("budget")
    if old != budget:
        sys.exit(f"{p} was made with budget {old}, not {budget}: delete it or use --force")
    if res.get("train_signature") != signature(load_split(seed)["train"][0].numpy()):
        sys.exit(f"{p} was made on other training trees (old split?): delete it or use --force")
    print(f"[{method} seed{seed}] result exists, skipping")
    return True


def write_eval(method: str, seed: int, family: str, per_wl: dict, data, *, budget: dict,
               params=None, params_note: str = "", complete: dict | None = None,
               uses_classifier: bool = True, extra: dict | None = None):
    """Writes the (method, seed) result file, the only input of make_tables.py, and the
    test probabilities of per_wl / complete (if given) to probs_path."""
    probs = {f"wl{w}": _pop_probs(v) for w, v in per_wl.items()}
    probs["complete"] = _pop_probs(complete)
    _pop_probs(extra)
    probs = {k: np.asarray(v, np.float32) for k, v in probs.items() if v is not None}
    res = {"dataset": SPEC.name, "method": method, "family": family, "seed": seed,
           "split": f"{D.SPLIT_CSV.name}:split_seed{seed}",
           "train_signature": signature(data["train"][0].numpy()), "test_signature": test_signature(data),
           "budget": budget, "backbone": BACKBONE,
           "classifier_id": classifier_id(seed) if uses_classifier else None,
           "n_test": D.EXPECTED_SIZES["test"], "params": params, "params_note": params_note,
           "per_wl": {str(w): v for w, v in per_wl.items()}, "complete": complete,
           "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "env": env_info(),
           "probs_sha256": probs_sha256(probs) if probs else None, **(extra or {})}
    p = eval_path(method, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    if probs:
        np.savez_compressed(probs_path(method, seed), **probs)
    else:
        probs_path(method, seed).unlink(missing_ok=True)        # never vote a stale file
    oa = [100 * per_wl[w]["overall_accuracy"] for w in range(3)]
    print(f"[{SPEC.name} {method} seed{seed}] test OA missing "
          + "/".join(SPEC.wl_names[w] for w in range(3)) + " = "
          + "/".join(f"{v:.2f}" for v in oa) + f"  avg {np.mean(oa):.2f}", flush=True)
    return res


@torch.no_grad()
def _fill_loop(clf, X: torch.Tensor, wl: int, fill_batch, device):
    """Classifies X with wavelength wl filled by fill_batch(pc, i) -> (B, N, channels of wl).
    Returns class probabilities, the per-channel summed squared fill error and the point count."""
    ch = SPEC.wavelength_channels[wl]
    out, sq = [], torch.zeros(len(ch), dtype=torch.float64, device=device)
    for i in range(0, len(X), EVAL_BATCH):
        pc = X[i:i + EVAL_BATCH].to(device, copy=True)        # never edit X itself
        true = pc[..., ch]                                    # a copy (list index)
        pc[..., ch] = fill_batch(pc, i)
        sq += ((pc[..., ch] - true).double() ** 2).sum((0, 1))
        out.append(clf(pc).float().softmax(-1).cpu())
    return torch.cat(out).numpy(), sq.cpu().numpy(), X.shape[0] * X.shape[1]


def fill_and_classify(clf, X: torch.Tensor, wl: int, fill_batch, device) -> np.ndarray:
    """Predictions of frozen classifier clf on X with wavelength wl filled in."""
    return _fill_loop(clf, X, wl, fill_batch, device)[0].argmax(1)


def eval_fill(clf, X: torch.Tensor, y: np.ndarray, wl: int, fill_batch, device) -> dict:
    """metrics() with wavelength wl filled, plus the RMSE of the filled values over all
    points ('rmse', and 'rmse_per_channel')."""
    probs, sq, n = _fill_loop(clf, X, wl, fill_batch, device)
    return {**metrics_probs(y, probs), "rmse": float(np.sqrt(sq.sum() / (n * len(sq)))),
            "rmse_per_channel": np.sqrt(sq / n).tolist()}


# ------------------------------------------------------------------ resumable training
def save_resume(path: Path, **state) -> None:
    """Mid-run checkpoint: the given objects' state_dicts / values + every RNG state."""
    blob = {k: (v.state_dict() if hasattr(v, "state_dict") else v) for k, v in state.items()}
    blob["rng"] = {"python": random.getstate(), "numpy": np.random.get_state(),
                   "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)                                   # atomic: never a half-written file


def load_resume(path: Path, device, **objs) -> dict | None:
    """Restores what save_resume saved, in place; returns the other saved values, or None."""
    if not path.exists():
        return None
    blob = torch.load(path, map_location=device, weights_only=False)
    for k, o in objs.items():
        o.load_state_dict(blob.pop(k))
    rng = blob.pop("rng")                       # RNG states must be CPU byte tensors
    random.setstate(rng["python"]); np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    return blob
