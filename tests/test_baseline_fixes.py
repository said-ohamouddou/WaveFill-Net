"""Baseline details: DiffPuter budget and scaling, ReMasker settings, missForest, fill
caches, timing, split and backbone folders."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import common as C
from baselines import diffputer_fill as DP

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# ------------------------------------------------------------------ DiffPuter budget
@GPU
def test_diffputer_runs_exactly_max_steps(tmp_path, monkeypatch):
    """8292 rows / batch 4096 = 3 steps per epoch: a 20-step budget must stop at 20, not
    at the end of the 7th epoch (21)."""
    C.init("titan")
    DP.COLS[:] = C.SPEC.imputer_cols
    steps = []

    class CountingAdam(torch.optim.Adam):
        def step(self, *a, **k):
            steps.append(1)
            return super().step(*a, **k)
    monkeypatch.setattr(torch.optim, "Adam", CountingAdam)
    monkeypatch.setattr(C, "DIFFPUTER_VAL_EVERY", 4)
    rng = np.random.default_rng(0)
    z = rng.standard_normal((8292, len(DP.COLS))).astype(np.float32) / 2
    zv = rng.standard_normal((512, len(DP.COLS))).astype(np.float32) / 2
    C.set_seed(0)
    _, _, st = DP.m_step(z, zv, SimpleNamespace(hid=32, max_steps=20), torch.device("cuda"),
                         tmp_path / "model.pt", "sig")
    assert len(steps) == 20
    assert st["best_step"] <= 20
    assert st["history"][-1]["epoch"] == 6               # the 7th, shortened epoch is scored


# ------------------------------------------------------------------ ReMasker settings
def test_remasker_uses_official_settings():
    """As alps-lab/remasker plugin_mae.py runs it: LayerNorm eps 1e-8, AdamW with its
    default weight decay 0.01 (the --weight_decay argument is never passed), betas
    (0.9, 0.95), warmup 40 of 600 epochs = 1/15 of the budget."""
    from baselines import remasker as RM
    C.init("titan")
    RM.COLS[:] = C.SPEC.imputer_cols
    model = RM.build_model()
    eps = {m.eps for m in model.modules() if isinstance(m, torch.nn.LayerNorm)}
    assert eps == {1e-8}
    opt = RM.make_optimizer(model, 1e-3)
    assert isinstance(opt, torch.optim.AdamW)
    assert opt.param_groups[0]["weight_decay"] == 0.01
    assert opt.param_groups[0]["betas"] == (0.9, 0.95)
    assert RM.warmup_steps(30_000) == 2_000 and RM.warmup_steps(200) == 13


def test_remasker_checkpoint_key_has_all_settings(tmp_path):
    """A checkpoint saved without the training settings, or with another lr / batch size, is not reused."""
    from baselines import remasker as RM
    args = SimpleNamespace(steps=30, batch_size=256, lr=1e-3, force=False)
    b = RM.budget(args)
    assert {"steps", "select", "lr", "batch_size", "settings"} <= set(b)
    assert RM.budget(SimpleNamespace(**{**vars(args), "lr": 2e-3})) != b
    assert RM.budget(SimpleNamespace(**{**vars(args), "batch_size": 512})) != b
    old = tmp_path / "remasker.pt"                       # key without the training settings
    torch.save({"completed": True, "budget": {"steps": 30, "select": C.SELECT},
                "train_signature": "s"}, old)
    with pytest.raises(SystemExit, match="remasker.pt"):
        C.reuse_finished(old, "cpu", budget=b, train_signature="s")


@GPU
def test_diffputer_checkpoint_checked(tmp_path):
    """A saved DiffPuter model is reused only with the same rows, steps, width, selection
    rule and protocol; one saved in another format (e.g. 50,094 steps saved as 50,000) stops."""
    C.init("titan")
    DP.COLS[:] = C.SPEC.imputer_cols
    rng = np.random.default_rng(0)
    z = rng.standard_normal((4096, len(DP.COLS))).astype(np.float32) / 2
    a = SimpleNamespace(hid=32, max_steps=2)
    ckpt, dev = tmp_path / "model.pt", torch.device("cuda")
    DP.m_step(z, z[:512], a, dev, ckpt, "sig")
    DP.m_step(z, z[:512], a, dev, ckpt, "sig")               # same run: reused
    for other in [SimpleNamespace(hid=32, max_steps=3), SimpleNamespace(hid=64, max_steps=2)]:
        with pytest.raises(SystemExit, match="model.pt"):
            DP.m_step(z, z[:512], other, dev, ckpt, "sig")
    st = torch.load(ckpt, weights_only=False)
    for k in ["protocol", "max_steps", "hid", "select"]:
        st.pop(k)
    torch.save(st, ckpt)                                     # without the training settings
    with pytest.raises(SystemExit, match="model.pt"):
        DP.m_step(z, z[:512], a, dev, ckpt, "sig")


def test_tables_accept_default_remasker_result():
    """A ReMasker result made with the default settings goes into the table; one with
    another learning rate does not."""
    import make_tables as MT
    from baselines import remasker as RM
    C.init("titan")
    full = {0: {"test_signature": "t", "train_signature": "s"}}
    r = {"test_signature": "t", "train_signature": "s", "budget": RM.default_budget()}
    assert MT.valid("remasker", 0, r, full) is None
    r["budget"] = {**r["budget"], "lr": 5e-4}
    assert MT.valid("remasker", 0, r, full) is not None


def test_tables_check_full_fill_settings():
    """Every pre-computed fill must record the benchmark's settings to enter the table:
    a DiffPuter result without protocol / chunk, HyperImpute on 1 training row, or kNN
    with another k are left out."""
    import make_tables as MT
    from baselines import classical_fill as CF
    from baselines import diffputer_fill as DPF
    from baselines import hyperimpute_fill as HF
    C.init("titan")
    full = {0: {"test_signature": "t", "train_signature": "s"}}

    def ok(method, budget):
        r = {"test_signature": "t", "train_signature": "s", "budget": budget}
        return MT.valid(method, 0, r, full) is None
    dp = DPF.default_params()
    assert ok("diffputer", dp)
    old = {k: dp[k] for k in ("sampling", "max_steps", "dim_t", "select")}
    assert not ok("diffputer", old)
    assert not ok("diffputer", {**dp, "chunk": 65536})
    assert ok("hyperimpute", HF.default_params())
    assert not ok("hyperimpute", {**HF.default_params(), "train_rows": 1})
    assert ok("knn", CF.PARAMS["knn"]) and not ok("knn", {"k": 5})
    assert ok("zero", {})


def test_diffputer_fill_settings_include_chunk_and_protocol():
    """The chunk size decides which random numbers each row gets, so it is part of a fill's
    identity, like the protocol."""
    from baselines import diffputer_fill as DPF
    C.init("titan")
    a = SimpleNamespace(sampling="1x20", max_steps=50_000, hid=1024, chunk=131072)
    p = DPF.params(a)
    assert p["chunk"] == 131072 and p["protocol"] == DPF.PROTOCOL
    assert DPF.params(SimpleNamespace(**{**vars(a), "chunk": 1024})) != p
    assert DPF.default_params() == p


def test_diffputer_scaling_is_official():
    """mean and population std of the training rows, as DiffPuter's mean_std, without
    an epsilon; a constant column stops the run instead of dividing by zero."""
    from baselines import diffputer_fill as DPF
    rows = np.random.default_rng(0).normal(size=(1000, 6)).astype(np.float32) * 0.003
    mean, std = DPF.scaling(rows)
    assert np.array_equal(mean, rows.mean(0)) and np.array_equal(std, rows.std(0))
    rows[:, 2] = 1.0
    with pytest.raises(SystemExit, match="constant"):
        DPF.scaling(rows)


@GPU
def test_dad_loss_exact_under_mixed_precision():
    """DGD trains under autocast; the DAD Gram matrices must still be float32, or large
    features overflow float16 and the step is lost (10% of steps on HeliALS)."""
    from baselines.robust_classifiers import dad_loss
    torch.manual_seed(0)
    fs, ft = torch.randn(16, 512).cuda() * 20, torch.randn(16, 512).cuda() * 20
    ref = dad_loss(fs, ft)
    with torch.autocast("cuda"):
        amp = dad_loss(fs.half(), ft.half())
    assert torch.isfinite(amp) and amp.dtype == torch.float32
    assert amp.item() == pytest.approx(ref.item(), rel=1e-3)


# ------------------------------------------------------------------ missForest
def _missforest_reference(M, miss_cols, seed, n_trees, leaf, max_iter=10):
    """Literal translation of R missForest (Stekhoven & Buehlmann 2012) for numeric data:
    mean start; each iteration refits, for every variable with missing values (fewest
    missing first), a random forest on its observed rows with all other variables as
    predictors, and predicts its missing rows; stops when the relative change
    sum((X - X_old)^2) / sum(X^2) increases for the first time, returning the previous
    imputation (or the last one after max_iter)."""
    from sklearn.ensemble import RandomForestRegressor
    X, nan = M.copy(), np.isnan(M)
    X[nan] = np.take(np.nanmean(M, 0), np.where(nan)[1])
    order = sorted(miss_cols, key=lambda j: nan[:, j].sum())
    conv_new, conv_old, it = 0.0, np.inf, 0
    while conv_new < conv_old and it < max_iter:
        if it:
            conv_old = conv_new
        X_old = X.copy()
        for j in order:
            pred = [c for c in range(M.shape[1]) if c != j]
            rf = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=leaf,
                                       max_features="sqrt", random_state=seed + j, n_jobs=-1)
            rf.fit(X[~nan[:, j]][:, pred], X[~nan[:, j], j])
            X[nan[:, j], j] = rf.predict(X[nan[:, j]][:, pred])
        it += 1
        conv_new = ((X - X_old) ** 2).sum() / (X ** 2).sum()
    return X if it == max_iter else X_old


@pytest.mark.parametrize("dataset", ["helials", "titan"])
def test_missforest_equals_reference(dataset):
    """Our missForest (forests fitted once on the complete training rows, predictions
    iterated on the test rows) gives the reference algorithm's imputation."""
    from baselines import classical_fill as CF
    C.init(dataset)
    cols = C.SPEC.imputer_cols
    rng = np.random.default_rng(0)
    n_tr, n_te, F_ = 600, 200, C.SPEC.input_dim
    base = rng.normal(size=(n_tr + n_te, 3))
    flat = np.zeros((n_tr + n_te, F_), np.float32)
    for c in cols:                                       # correlated channels
        flat[:, c] = base @ rng.normal(size=3) + 0.1 * rng.normal(size=n_tr + n_te)
    tr, te = flat[:n_tr], flat[n_tr:]
    wl = 1
    miss = C.SPEC.wavelength_channels[wl]
    ours, _ = CF.missforest(tr, te, wl, seed=3, train_rows=n_tr, n_trees=20, leaf=5)
    M = np.concatenate([tr[:, cols], te[:, cols]]).astype(np.float64)
    mc = [cols.index(c) for c in miss]
    M[n_tr:, mc] = np.nan
    ref = _missforest_reference(M, mc, seed=3, n_trees=20, leaf=5)[n_tr:, mc]
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------------------ timing
def test_cpu_fills_retimed_not_read_from_run(tmp_path, monkeypatch):
    """The CPU imputers are timed in the timing pass itself (fit excluded): the result
    does not depend on the time recorded when the fill was made."""
    import timing as TM
    C.init("titan")
    monkeypatch.setattr(C, "RUNS", tmp_path)
    monkeypatch.setattr(C, "CLS_RUNS", tmp_path / "ptv2")
    rng = np.random.default_rng(0)
    Xtr = rng.random((200, 1024, C.SPEC.input_dim), dtype=np.float32)   # 204,800 rows
    X = rng.random((8, 1024, C.SPEC.input_dim), dtype=np.float32)
    ms = TM.cpu_fill_ms("linear", Xtr, X, 0)
    assert len(ms) == 3 and all(0 < v < 1000 for v in ms)
    assert TM.cpu_fill_ms("zero", Xtr, X, 0) == [0.0, 0.0, 0.0]


@GPU
def test_diffputer_retimed_with_trained_model(tmp_path, monkeypatch):
    import timing as TM
    C.init("titan")
    monkeypatch.setattr(C, "RUNS", tmp_path)
    monkeypatch.setattr(C, "CLS_RUNS", tmp_path / "ptv2")
    monkeypatch.setattr(C, "DIFFPUTER_STEPS", 2)
    monkeypatch.setattr(DP, "DEFAULT_SAMPLING", "1x2")
    rng = np.random.default_rng(0)
    Xtr = rng.random((4, 1024, C.SPEC.input_dim), dtype=np.float32)
    X = rng.random((2, 1024, C.SPEC.input_dim), dtype=np.float32)
    dev = torch.device("cuda")
    assert TM.diffputer_fill_ms(Xtr, X, 0, dev) is None          # no trained model yet
    DP.COLS[:] = C.SPEC.imputer_cols
    rows = Xtr[..., DP.COLS].reshape(-1, len(DP.COLS))
    mean, std = DP.scaling(rows)
    z = ((rows - mean) / std / 2).astype(np.float32)
    ckpt = tmp_path / "imputers" / "diffputer" / "seed0" / f"model_2steps_{C.SELECT}.pt"
    ckpt.parent.mkdir(parents=True)
    a = SimpleNamespace(hid=DP.DEFAULT_HID, max_steps=2)
    DP.m_step(z, z, a, dev, ckpt, C.signature(Xtr))
    ms = TM.diffputer_fill_ms(Xtr, X, 0, dev)
    assert len(ms) == 3 and all(v > 0 for v in ms)


def test_ms_cell_marks_times_recorded_during_run():
    import timing as TM
    assert TM.ms_cell({"ms_per_tree": 3.456, "ms_during_run": False}) == "3.46"
    assert TM.ms_cell({"ms_per_tree": 3.456, "ms_during_run": True}) == "3.46*"
    assert TM.ms_cell({"ms_per_tree": None}) == "--"


# ------------------------------------------------------------------ fill caches
KEY = {"test_signature": "aaa", "train_signature": "bbb", "max_steps": 50000}


def test_partial_cache_reused_with_same_key(tmp_path):
    import fill_cache as FC
    p = tmp_path / "seed0_partial.npz"
    FC.save_partial(p, KEY, {"wl0": np.ones(3)}, {"0": 1.5})
    arrays, ms = FC.load_partial(p, dict(KEY))
    assert list(arrays) == ["wl0"] and ms == {"0": 1.5}


@pytest.mark.parametrize("other", [{**KEY, "max_steps": 200}, {**KEY, "train_signature": "ccc"}])
def test_partial_cache_from_other_run_discarded(tmp_path, other, capsys):
    import fill_cache as FC
    p = tmp_path / "seed0_partial.npz"
    FC.save_partial(p, KEY, {"wl0": np.ones(3)}, {"0": 1.5})
    assert FC.load_partial(p, other) == ({}, {})
    assert not p.exists() and "discarded" in capsys.readouterr().out


def test_partial_cache_without_key_discarded(tmp_path):
    """A cache without a key (times only) cannot be trusted."""
    import fill_cache as FC
    p = tmp_path / "seed0_partial.npz"
    np.savez(p, wl0=np.ones(3))
    p.with_suffix(".json").write_text('{"0": 1.5}')
    assert FC.load_partial(p, KEY) == ({}, {})


def test_finished_fill_checked(tmp_path):
    import fill_cache as FC
    p = tmp_path / "seed0.npz"
    assert not FC.finished(p, KEY)                       # nothing yet
    np.savez(p, wl0=np.ones(3))
    p.with_suffix(".json").write_text(__import__("json").dumps({"key": KEY}))
    assert FC.finished(p, dict(KEY))
    with pytest.raises(SystemExit, match="seed0.npz"):
        FC.finished(p, {**KEY, "max_steps": 200})


# ------------------------------------------------------------------ data
def test_load_split_follows_dataset():
    """Switching dataset in one process must not return the previous dataset's trees."""
    for ds in ["helials", "titan", "helials"]:
        C.init(ds)
        assert C.load_split(0)["test"][0].shape[-1] == C.SPEC.input_dim, ds


# ------------------------------------------------------------------ backbones
def test_backbone_folders():
    """Classifier-dependent results live under runs/<dataset>/<backbone>/; the fills and the
    ReMasker / DiffPuter models are shared by every backbone."""
    import baselines.classical_fill as CF
    try:
        C.init("titan", "dgcnn")
        assert C.BACKBONE == "DGCNN" and C.CLS_RUNS == C.RUNS / "dgcnn"
        assert C.frozen_classifier_path(0) == C.RUNS / "dgcnn" / "full" / "seed0" / "model.pt"
        assert C.eval_path("knn", 0) == C.RUNS / "dgcnn" / "eval" / "knn" / "seed0.json"
        dg_fill = CF.fill_path("knn", 0)
        assert type(C.make_classifier().backbone).__name__.lower().startswith("dgcnn")
        C.init("titan")
        assert C.BACKBONE == "PointTransformerV2" and C.CLS_RUNS == C.RUNS / "ptv2"
        assert CF.fill_path("knn", 0) == dg_fill == C.RUNS / "filled" / "knn" / "seed0.npz"
    finally:
        C.init("titan")


def test_backbone_arg():
    import argparse
    p = argparse.ArgumentParser()
    C.add_dataset_arg(p)
    assert p.parse_args(["--dataset", "titan"]).backbone == "ptv2"
    assert p.parse_args(["--dataset", "titan", "--backbone", "dgcnn"]).backbone == "dgcnn"


# ------------------------------------------------------------------ split
def test_split_changes_with_seed():
    """Each seed has its own train / val split; the test set is the same for every seed."""
    C.init("helials")
    d = {s: C.load_split(s) for s in range(5)}
    val = {C.signature(d[s]["val"][0].numpy()) for s in d}
    test = {C.signature(d[s]["test"][0].numpy()) for s in d}
    assert len(val) == 5 and len(test) == 1


def test_split_is_90_10():
    """958 training / 107 validation trees per seed (90 / 10, stratified), 5261 test trees."""
    C.init("helials")
    for s in range(5):
        d = C.load_split(s)
        assert [len(d[k][1]) for k in ("train", "val", "test")] == [958, 107, 5261]


def test_have_eval_refuses_other_trees(tmp_path, monkeypatch):
    """A result file made on other training trees stops the run instead of being reused."""
    C.init("helials")
    monkeypatch.setattr(C, "CLS_RUNS", tmp_path)
    p = C.eval_path("full", 0)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"budget": {"e": 1}, "train_signature": "other trees"}))
    with pytest.raises(SystemExit, match="other training trees"):
        C.have_eval("full", 0, {"e": 1})
    good = C.signature(C.load_split(0)["train"][0].numpy())
    p.write_text(json.dumps({"budget": {"e": 1}, "train_signature": good}))
    assert C.have_eval("full", 0, {"e": 1})
