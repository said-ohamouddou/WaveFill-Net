#!/usr/bin/env python3
"""Train and evaluate the WaveFill-Net imputers through frozen classifier seed s
(feature loss, common.IMP_RECIPE; one random missing wavelength per batch).

--loss recon trains on the reconstruction error of the missing channels instead (MSE),
for the objective ablation (ablation_studies/objective.sh); its results go to <method>_<tag>.

Two checkpoints are kept: the highest validation OA (reported; ties -> lower validation
feature loss) and the lowest validation feature loss ("min_val_feat" in the result file).

Usage:
    python -m wavefill_net.train --dataset helials --method cmkan
    python -m wavefill_net.train --dataset titan --method cmkan --seeds 0 --epochs 1 --tag smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C
from wavefill_net import imputers as W

METHODS = ["mlp", "relukan", "fastkan", "cmrelukan", "cmkan", "cmkan_noctx"]


def split(pc, wl):
    vis, miss = C.SPEC.visible_missing(wl)
    return pc[..., :3], pc[..., vis], pc[..., miss]


def fill(pc, wl, pred):
    out = pc.clone()
    out[..., C.SPEC.wavelength_channels[wl]] = pred
    return out


def wl_ids(n, wl, device):
    return torch.full((n,), wl, dtype=torch.long, device=device)


def budget(args):
    return {"epochs": args.epochs, "loss": args.loss, "select": C.OA_SELECT}


def imputer_loss(kind, clf, pc, wl, pred):
    """Training loss: "feat" (frozen-classifier features, the method) or "recon" (MSE of the
    filled channels against the true ones)."""
    if kind == "recon":
        return F.mse_loss(pred, split(pc, wl)[2])
    return C.feat_loss(clf, fill(pc, wl, pred), pc)


@torch.no_grad()
def complete_features(clf, X, device) -> torch.Tensor:
    """Frozen-classifier features of the complete trees X."""
    return torch.cat([clf.backbone.forward_features(X[i:i + C.EVAL_BATCH].to(device)).float()
                      for i in range(0, len(X), C.EVAL_BATCH)])


@torch.no_grad()
def val_feat(clf, model, X, device, fc: torch.Tensor):
    """Validation feature loss (as feat_loss, over all trees), averaged over the 3 missing
    wavelengths; `fc` are the complete-tree features."""
    model.eval()
    out = []
    for wl in range(3):
        ff = []
        for i in range(0, len(X), C.EVAL_BATCH):
            pc = X[i:i + C.EVAL_BATCH].to(device)
            xyz, vis, _ = split(pc, wl)
            v = model(xyz, vis, wl_ids(len(pc), wl, device))
            ff.append(clf.backbone.forward_features(fill(pc, wl, v)).float())
        out.append((F.mse_loss(torch.cat(ff), fc) / (fc.var() + 1e-6)).item())
    return float(np.mean(out))


def train_one(args, seed, data, device):
    name = C.run_name(args.method, args.tag)
    rd = C.CLS_RUNS / "imputers" / name / f"seed{seed}"
    rd.mkdir(parents=True, exist_ok=True)
    ckpt, resume = rd / "imputer.pt", rd / "last.pt"
    C.set_seed(seed)
    model = W.build(args.method).to(device)
    clf_id = C.classifier_id(seed)
    if args.force:
        resume.unlink(missing_ok=True)
    elif (st := C.reuse_finished(ckpt, device, budget=budget(args),
                                 classifier_id=clf_id)) is not None:
        model.load_state_dict(st["model_state"])
        print(f"[{name} seed{seed}] reusing {ckpt}")
        return model, st
    R = C.IMP_RECIPE
    clf = C.load_frozen_classifier(seed, device)
    (Xtr, ytr), (Xva, yva) = data["train"], data["val"]
    Xtr_d = Xtr.to(device)
    fc_val = complete_features(clf, Xva, device)
    opt = torch.optim.Adam(model.parameters(), lr=R["lr"], weight_decay=R["weight_decay"])
    sched = C.cosine_warmup(opt, args.epochs, warmup=min(R["warmup"], max(1, args.epochs // 5)))
    print(f"[{name} seed{seed}] params {C.n_params(model):,}  loss {args.loss}", flush=True)
    history, start = [], 0
    best, best_feat = C.BestTracker(maximize=True), C.BestTracker()   # val OA / val feat
    st = C.load_resume(resume, device, model=model, opt=opt, sched=sched)
    if st is not None:
        if st["budget"] != budget(args) or st["classifier_id"] != clf_id:
            sys.exit(f"{resume} belongs to another run; use --force")
        start, history = st["epoch"] + 1, st["history"]
        best, best_feat = C.BestTracker(st["best"]), C.BestTracker(st["best_feat"])
        print(f"[{name} seed{seed}] resuming after epoch {start}", flush=True)
    for ep in range(start, args.epochs):
        model.train()
        t0, nb = time.time(), 0
        loss_t = l1_t = torch.zeros((), dtype=torch.float64, device=device)  # summed on the GPU
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm) - R["batch_size"] + 1, R["batch_size"]):     # drop last
            idx = perm[i:i + R["batch_size"]]
            pc = Xtr_d[idx.to(device)]
            wl = int(torch.randint(0, 3, (1,)).item())
            xyz, vis, real = split(pc, wl)
            pred = model(xyz, vis, wl_ids(len(pc), wl, device))
            loss = imputer_loss(args.loss, clf, pc, wl, pred)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), R["grad_clip"])
            opt.step()
            loss_t = loss_t + loss.detach()
            l1_t = l1_t + F.l1_loss(pred.detach(), real)
            nb += 1
        sched.step()
        loss_t, l1_t = loss_t.item(), l1_t.item()                       # one sync per epoch
        v_feat = val_feat(clf, model, Xva, device, fc_val)
        val_oa = {str(wl): float((predict(clf, model, Xva, wl, device) == yva.numpy()).mean())
                  for wl in range(3)}
        is_best = best.update(float(np.mean(list(val_oa.values()))), ep, model, tie=v_feat)
        is_best_feat = best_feat.update(v_feat, ep, model)
        history.append({"epoch": ep, "lr": opt.param_groups[0]["lr"], args.loss: loss_t / nb,
                        "l1": l1_t / nb, "val_feat": v_feat, "val_oa": val_oa,
                        "time_s": time.time() - t0})
        print(f"[{name} seed{seed}] ep {ep + 1:3d}/{args.epochs} {args.loss} {loss_t / nb:.4f} "
              f"l1 {l1_t / nb:.4f} val feat {v_feat:.4f}{' *' if is_best_feat else '  '} val OA "
              + "/".join(f"{100 * v:.1f}" for v in val_oa.values()) + (" *" if is_best else "  ")
              + f" ({time.time() - t0:.0f}s)", flush=True)
        C.save_resume(resume, model=model, opt=opt, sched=sched, epoch=ep, budget=budget(args),
                      classifier_id=clf_id, history=history, best=best.state(),
                      best_feat=best_feat.state())
    last_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    st = {"model_state": best.weights, "last_state": last_state, "best_epoch": best.step,
          "best_val_oa": best.score, "best_val_feat": best.tie,
          "feat_state": best_feat.weights, "feat_epoch": best_feat.step,
          "feat_val_feat": best_feat.score, "budget": budget(args), "completed": True,
          "kind": args.method, "hidden": getattr(model, "hidden_width", None), "recipe": R,
          "classifier_id": clf_id, "train_wall_s": sum(h["time_s"] for h in history)}
    torch.save(st, ckpt)
    (rd / "history.json").write_text(json.dumps(history, indent=1))
    resume.unlink(missing_ok=True)
    model.load_state_dict(best.weights)
    print(f"[{name} seed{seed}] kept epoch {best.step + 1} (val OA {100 * best.score:.1f}); "
          f"lowest val feat: epoch {best_feat.step + 1} ({best_feat.score:.4f})", flush=True)
    return model, st


def fill_fn(model, wl, device):
    """fill_batch for common.fill_and_classify / eval_fill."""
    model.eval()

    def fill_batch(pc, _):
        xyz, vis, _ = split(pc, wl)
        return model(xyz, vis, wl_ids(len(pc), wl, device))
    return fill_batch


def predict(clf, model, X, wl, device):
    """Frozen-classifier predictions on X with wavelength wl filled by the imputer."""
    return C.fill_and_classify(clf, X, wl, fill_fn(model, wl, device), device)


def evaluate(args, seed, model, st, data, device):
    """Tests the reported checkpoint; also records the min_val_feat checkpoint's results
    and the last-epoch test OA."""
    clf = C.load_frozen_classifier(seed, device)
    Xte, yte = data["test"]
    y = yte.numpy()
    per_wl = {wl: C.eval_fill(clf, Xte, y, wl, fill_fn(model, wl, device), device)
              for wl in range(3)}
    extra = {"selection": {"rule": C.OA_SELECT, "score": "val_oa", "tie": "val_feat",
                           "epoch": st["best_epoch"] + 1, "val_oa": st["best_val_oa"],
                           "val_feat": st["best_val_feat"]}}
    # released checkpoints keep only the reported weights: the other two are optional
    other = W.build(args.method).to(device)
    if "feat_state" in st:
        other.load_state_dict(st["feat_state"])
        feat_wl = {str(wl): C.eval_fill(clf, Xte, y, wl, fill_fn(other, wl, device), device)
                   for wl in range(3)}
        extra["min_val_feat"] = {"rule": C.SELECT, "epoch": st["feat_epoch"] + 1,
                                 "val_feat": st["feat_val_feat"], "per_wl": feat_wl}
    if "last_state" in st:
        other.load_state_dict(st["last_state"])
        last_oa = [100 * float((predict(clf, other, Xte, wl, device) == y).mean()) for wl in range(3)]
        extra["last_epoch_oa"] = {"per_wl": last_oa, "avg": float(np.mean(last_oa))}
    extra["train_wall_s"] = st.get("train_wall_s")
    C.write_eval(C.run_name(args.method, args.tag), seed, "imputer", per_wl, data, budget=budget(args),
                 params=C.n_params(model),
                 params_note=f"imputer only (hidden {st.get('hidden')}); frozen classifier not counted",
                 extra=extra)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_run_args(p)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--epochs", type=int, default=C.IMP_RECIPE["epochs"])
    p.add_argument("--loss", choices=["feat", "recon"], default=C.IMP_RECIPE["loss"],
                   help="training loss (recon: objective ablation; use with --tag recon)")
    args = p.parse_args()
    C.init(args.dataset, args.backbone)
    device = torch.device("cuda")
    for s in C.parse_seeds(args.seeds):
        if not args.force and C.have_eval(C.run_name(args.method, args.tag), s, budget(args)):
            continue
        data = C.load_split(s)
        model, st = train_one(args, s, data, device)
        evaluate(args, s, model, st, data, device)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
