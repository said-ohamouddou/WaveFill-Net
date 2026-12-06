#!/usr/bin/env python3
"""Train and evaluate the classifier-sized models (recipe: common.CLS_RECIPE).

--method full       classifier on complete input; its model.pt is the frozen classifier
                    used by every imputer and by the DGD teacher
--method retrained  one classifier per missing wavelength, on the remaining channels

The checkpoint (model.pt) has the highest validation OA in the setting the method is
tested in, ties -> lower validation loss; final.pt is the last epoch.

Usage:
    python train_classifiers.py --dataset helials --method full
    python train_classifiers.py --dataset titan --method retrained --seeds 0 --epochs 2 --tag smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

import common as C

# ------------------------------------------------------------------ availability
def availability(missing: int | None, n: int, device) -> torch.Tensor:
    a = torch.ones(n, 3, dtype=torch.bool, device=device)
    if missing is not None:
        a[:, missing] = False
    return a


def zero_missing(pc: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    keep = torch.ones(pc.shape[0], 1, pc.shape[-1], device=pc.device, dtype=pc.dtype)
    for m, ch in C.SPEC.wavelength_channels.items():
        keep[:, 0, ch] = avail[:, m:m + 1].to(pc.dtype)
    return pc * keep


# ------------------------------------------------------------------ method wrappers
class Method:
    """train_loss(pc, y, crit) -> (loss, logits); predict(pc, missing) -> logits;
    val_loss(pc, y, crit, missing) -> the training loss with that wavelength missing."""
    name = ""
    family = "robust"

    def __init__(self, seed, device, wl=None):
        self.seed, self.device, self.wl = seed, device, wl

    def parameters(self):
        return self.model.parameters()

    def val_loss(self, pc, y, crit, missing):
        return crit(self.predict(pc, missing), y)


class Full(Method):
    name, family = "full", "reference"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.model = C.make_classifier().to(self.device)

    def train_loss(self, pc, y, crit):
        logits = self.model(pc)
        return crit(logits, y), logits

    def predict(self, pc, missing):
        if missing is not None:                       # frozen classifier, zeroed wavelength
            pc = zero_missing(pc, availability(missing, len(pc), pc.device))
        return self.model(pc)


class Retrained(Method):
    name, family = "retrained", "reference"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.keep = C.SPEC.kept_channels(self.wl)
        self.model = C.make_classifier(len(self.keep)).to(self.device)

    def train_loss(self, pc, y, crit):
        logits = self.model(pc[..., self.keep])
        return crit(logits, y), logits

    def predict(self, pc, missing):
        assert missing == self.wl
        return self.model(pc[..., self.keep])


METHODS = {m.name: m for m in (Full, Retrained)}


# ------------------------------------------------------------------ loop
@torch.no_grad()
def probs_all(meth, X, missing, device):
    meth.model.eval()
    out = [meth.predict(X[i:i + C.EVAL_BATCH].to(device, non_blocking=True), missing).float()
           .softmax(-1).cpu() for i in range(0, len(X), C.EVAL_BATCH)]
    return torch.cat(out).numpy()


def predict_all(meth, X, missing, device):
    return probs_all(meth, X, missing, device).argmax(1)


@torch.no_grad()
def val_loss_all(meth, X, y, crit, missing, device):
    """Mean validation loss over all validation trees."""
    meth.model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(X), C.EVAL_BATCH):
        pc, yy = X[i:i + C.EVAL_BATCH].to(device), y[i:i + C.EVAL_BATCH].to(device)
        tot += float(meth.val_loss(pc, yy, crit, missing)) * len(yy); n += len(yy)
    return tot / n


def budget(args):
    return {"epochs": args.epochs, "tau": args.tau, "select": C.OA_SELECT}


def run_dir(args, seed, wl):
    tag = f"seed{seed}" + ("" if wl is None else f"_miss{wl}")
    return C.CLS_RUNS / C.run_name(args.method, args.tag) / tag


def train_one(args, seed, wl, data, device, methods=METHODS):
    rd = run_dir(args, seed, wl)
    rd.mkdir(parents=True, exist_ok=True)
    ckpt, final, hist_path, resume = rd / "model.pt", rd / "final.pt", rd / "history.json", rd / "last.pt"
    C.set_seed(seed)
    meth = methods[args.method](seed, device, wl=wl)
    (Xtr, ytr), (Xva, yva) = data["train"], data["val"]
    train_sig = C.signature(Xtr.numpy())
    if args.force:
        resume.unlink(missing_ok=True)
    elif hist_path.exists() and (state := C.reuse_finished(
            ckpt, device, budget=budget(args), train_signature=train_sig)) is not None:
        meth.model.load_state_dict(state["model_state"])
        print(f"[{rd.name}] reusing finished run {ckpt}")
        return meth, json.loads(hist_path.read_text())

    R = C.CLS_RECIPE
    opt = C.build_optimizer(meth.model, lr=R["lr"], weight_decay=R["weight_decay"])
    sched = C.cosine_warmup(opt, args.epochs, R["warmup"])
    scaler = torch.amp.GradScaler("cuda", enabled=R["amp"])
    crit = C.LogitAdjustedCE(ytr, args.tau, R["label_smoothing"]).to(device)
    aug = C.PaperAugmenter()
    Xtr_d, ytr_d = Xtr.to(device), ytr.to(device)
    val_missing = [wl] if args.method == "retrained" else (
        [None] if args.method == "full" else [0, 1, 2])
    history, start, best = [], 0, C.BestTracker(maximize=True)
    st = C.load_resume(resume, device, model=meth.model, opt=opt, sched=sched, scaler=scaler)
    if st is not None:
        if st["budget"] != budget(args):
            sys.exit(f"{resume}: another run (budget); use --force")
        start, history, best = st["epoch"] + 1, st["history"], C.BestTracker(st["best"])
        print(f"[{rd.name}] resuming after epoch {start}", flush=True)
    for ep in range(start, args.epochs):
        meth.model.train()
        t0, seen = time.time(), 0
        tot = torch.zeros((), dtype=torch.float64, device=device)      # summed on the GPU
        correct = torch.zeros((), dtype=torch.long, device=device)
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm) - R["batch_size"] + 1, R["batch_size"]):   # drop last
            idx = perm[i:i + R["batch_size"]].to(device)
            pc, y = aug(Xtr_d[idx]), ytr_d[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=R["amp"]):
                loss, logits = meth.train_loss(pc, y, crit)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(meth.model.parameters(), R["grad_clip"])
            scaler.step(opt); scaler.update()
            tot = tot + loss.detach().double() * len(y); seen += len(y)
            correct = correct + (logits.argmax(-1) == y).sum()
        sched.step()
        tot, correct = tot.item(), correct.item()                       # one sync per epoch
        v_loss = float(np.mean([val_loss_all(meth, Xva, yva, crit, m, device)
                                for m in val_missing]))                  # tie-break
        val = {str(m): accuracy_score(yva.numpy(), predict_all(meth, Xva, m, device))
               for m in val_missing}
        v_oa = float(np.mean(list(val.values())))                       # selection
        is_best = best.update(v_oa, ep, meth.model, tie=v_loss)
        history.append({"epoch": ep, "lr": opt.param_groups[0]["lr"], "loss": tot / seen,
                        "train_oa": correct / seen, "val_loss": v_loss, "val_oa": val,
                        "time_s": time.time() - t0})
        print(f"[{args.method} {rd.name}] ep {ep + 1:3d}/{args.epochs} loss {tot / seen:.3f} "
              f"train {100 * correct / seen:.1f} val loss {v_loss:.4f}{' *' if is_best else '  '}"
              f" val OA " + " ".join(f"{100 * v:.1f}" for v in val.values())
              + f" ({time.time() - t0:.0f}s)", flush=True)
        C.save_resume(resume, model=meth.model, opt=opt, sched=sched, scaler=scaler,
                      epoch=ep, budget=budget(args), history=history, best=best.state())
    meta = {"budget": budget(args), "completed": True, "seed": seed, "wl": wl, "recipe": R,
            "tau": args.tau, "epochs": args.epochs, "train_signature": train_sig,
            "train_wall_s": sum(h["time_s"] for h in history)}
    torch.save({"model_state": meth.model.state_dict(), "epoch": args.epochs - 1, **meta}, final)
    torch.save({"model_state": best.weights, "best_epoch": best.step,
                "best_val_oa": best.score, "best_val_loss": best.tie, **meta}, ckpt)
    hist_path.write_text(json.dumps(history, indent=1))
    resume.unlink(missing_ok=True)
    meth.model.load_state_dict(best.weights)
    print(f"[{rd.name}] kept epoch {best.step + 1} (val OA {100 * best.score:.1f}, "
          f"val loss {best.tie:.4f})", flush=True)
    del Xtr_d, ytr_d
    return meth, history


def evaluate(args, seed, models, data, device):
    """Tests the kept checkpoints (models: {wl or None: Method}); also records the
    last-epoch test OA."""
    Xte, yte = data["test"]
    yte = yte.numpy()
    per_wl = {w: C.metrics_probs(yte, probs_all(models.get(w, models.get(None)), Xte, w, device))
              for w in range(3)}
    complete = (None if args.method == "retrained"
                else C.metrics_probs(yte, probs_all(models[None], Xte, None, device)))
    sel, last_oa = {}, []
    for w in range(3):
        key = w if args.method == "retrained" else None
        meth, rd = models[key], run_dir(args, seed, key)
        kept = torch.load(rd / "model.pt", map_location="cpu", weights_only=False)
        sel[str(key)] = {"epoch": kept["best_epoch"] + 1, "val_oa": kept["best_val_oa"],
                         "val_loss": kept["best_val_loss"]}
        kept_state = {k: v.clone() for k, v in meth.model.state_dict().items()}
        meth.model.load_state_dict(torch.load(rd / "final.pt", map_location=device,
                                              weights_only=False)["model_state"])
        last_oa.append(100 * float((predict_all(meth, Xte, w, device) == yte).mean()))
        meth.model.load_state_dict(kept_state)
    first = next(iter(models.values()))
    p = C.n_params(first.model)
    params = 3 * p if args.method == "retrained" else p
    note = {"retrained": "3 classifiers (one per missing wavelength)",
            "full": "frozen classifier; missing wavelength set to zero"}.get(args.method, "one classifier")
    C.write_eval(C.run_name(args.method, args.tag), seed, first.family, per_wl, data, budget=budget(args),
                 params=params, params_note=note, complete=complete,
                 uses_classifier=args.method in ("full", "dgd"),
                 extra={"selection": {"rule": C.OA_SELECT, "score": "val_oa", "tie": "val_loss",
                                      "kept": sel},
                        "last_epoch_oa": {"per_wl": last_oa, "avg": float(np.mean(last_oa))}})


def main(methods: dict = METHODS, doc: str = __doc__):
    p = argparse.ArgumentParser(description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(p)
    p.add_argument("--method", required=True, choices=list(methods))
    p.add_argument("--epochs", type=int, default=C.CLS_RECIPE["epochs"])
    p.add_argument("--tau", type=float, default=C.CLS_RECIPE["logit_adjust_tau"],
                   help="logit adjustment (0 = plain cross-entropy; use with --tag)")
    args = p.parse_args()
    C.init(args.dataset, args.backbone)
    device = torch.device("cuda")
    for s in C.parse_seeds(args.seeds):
        if not args.force and C.have_eval(C.run_name(args.method, args.tag), s, budget(args)):
            continue
        data = C.load_split(s)
        print(f"seed {s} split sizes:", {k: len(v[1]) for k, v in data.items()}, "test sig",
              C.test_signature(data), flush=True)
        wls = [0, 1, 2] if args.method == "retrained" else [None]
        models = {}
        for wl in wls:
            models[wl], _ = train_one(args, s, wl, data, device, methods)
        if args.method == "full":              # the frozen classifier the imputers load
            src = run_dir(args, s, None) / "model.pt"
            dst = C.frozen_classifier_path(s)
            if not args.tag and src != dst:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
        evaluate(args, s, models, data, device)
        del models
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
