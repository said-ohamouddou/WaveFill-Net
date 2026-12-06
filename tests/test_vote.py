"""5-seed majority vote: test probabilities saved next to each result file, voted in make_tables."""
import json

import numpy as np

import common as C
import make_tables as MT


def test_majority_vote_ties_go_to_higher_summed_probability():
    p = np.zeros((5, 3, 3), np.float32)
    p[:, 0, 1] = 0.9                                   # tree 0: all seeds say class 1
    for s, c in enumerate([0, 0, 2, 2, 1]):            # tree 1: tie between 0 and 2 (2 votes each)
        p[s, 1, c] = 0.6 if c != 2 else 0.9
    for s, c in enumerate([2, 2, 2, 0, 0]):            # tree 2: majority 2 despite low probability
        p[s, 2, c] = 0.4 if c == 2 else 0.99
    assert MT.majority_vote(p).tolist() == [1, 2, 2]


def test_write_eval_saves_probs_outside_json(tmp_path, monkeypatch):
    C.init("titan")
    monkeypatch.setattr(C, "CLS_RUNS", tmp_path)
    y = np.array([0, 1, 1])
    probs = np.eye(C.NUM_CLASSES, dtype=np.float32)[[0, 1, 2]]
    per_wl = {w: C.metrics_probs(y, probs) for w in range(3)}
    data = C.load_split(0)
    C.write_eval("m", 0, "imputer", per_wl, data, budget={}, complete=C.metrics_probs(y, probs),
                 uses_classifier=False, extra={"other": {"0": C.metrics_probs(y, probs)}})
    res = json.loads(C.eval_path("m", 0).read_text())
    assert "_probs" not in json.dumps(res)
    assert res["per_wl"]["0"]["overall_accuracy"] == 2 / 3
    z = np.load(C.probs_path("m", 0))
    assert sorted(z.files) == ["complete", "wl0", "wl1", "wl2"]
    assert np.allclose(z["wl1"], probs, atol=1e-3)


def _write(tmp_path, monkeypatch, probs):
    C.init("titan")
    monkeypatch.setattr(C, "CLS_RUNS", tmp_path)
    y = np.zeros(len(probs), int)
    data = C.load_split(0)
    return C.write_eval("m", 0, "imputer", {w: C.metrics_probs(y, probs) for w in range(3)}, data,
                        budget={}, uses_classifier=False)


def test_probs_saved_exactly(tmp_path, monkeypatch):
    """Near-ties must survive the round trip: the vote uses the same argmax as the result."""
    probs = np.full((2, C.NUM_CLASSES), 0.0, np.float32)
    probs[:, 0], probs[:, 1] = 0.45001, 0.45003
    _write(tmp_path, monkeypatch, probs)
    z = np.load(C.probs_path("m", 0))
    assert np.array_equal(z["wl0"], probs) and (z["wl0"].argmax(1) == 1).all()


def test_vote_refuses_probs_not_matching_result(tmp_path, monkeypatch):
    probs = np.eye(C.NUM_CLASSES, dtype=np.float32)[[0, 1, 2]]
    res = _write(tmp_path, monkeypatch, probs)
    assert MT.load_probs(res, C.probs_path("m", 0)) is not None
    np.savez_compressed(C.probs_path("m", 0), wl0=probs[::-1], wl1=probs, wl2=probs)   # stale file
    assert MT.load_probs(res, C.probs_path("m", 0)) is None


def test_result_without_probs_removes_old_file(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch, np.eye(C.NUM_CLASSES, dtype=np.float32)[[0, 1, 2]])
    data = C.load_split(0)
    C.write_eval("m", 0, "imputer", {w: C.metrics(np.zeros(3, int), np.zeros(3, int)) for w in range(3)},
                 data, budget={}, uses_classifier=False)
    assert not C.probs_path("m", 0).exists()
