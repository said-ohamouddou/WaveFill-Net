"""Shared run helpers in common.py."""
import argparse

import pytest
import torch

import common as C


def test_parse_seeds():
    assert C.parse_seeds("0,1,2") == [0, 1, 2]
    assert C.parse_seeds(" 3 ") == [3]


def test_run_name():
    assert C.run_name("cmkan", "") == "cmkan"
    assert C.run_name("cmkan", "smoke") == "cmkan_smoke"


def test_add_run_args():
    p = argparse.ArgumentParser()
    C.add_run_args(p)
    a = p.parse_args(["--dataset", "helials"])
    assert (a.seeds, a.tag, a.force) == ("0,1,2,3,4", "", False)


def test_reuse_finished(tmp_path):
    ckpt = tmp_path / "model.pt"
    assert C.reuse_finished(ckpt, "cpu", budget=1) is None
    torch.save({"completed": True, "budget": 1, "train_signature": "a"}, ckpt)
    assert C.reuse_finished(ckpt, "cpu", budget=1, train_signature="a")["budget"] == 1
    with pytest.raises(SystemExit):
        C.reuse_finished(ckpt, "cpu", budget=2)
    torch.save({"completed": False, "budget": 1}, ckpt)
    with pytest.raises(SystemExit):
        C.reuse_finished(ckpt, "cpu", budget=1)


def test_env_info_keys():
    assert set(C.env_info()) == {"python", "torch", "cuda", "cudnn", "gpu"}
