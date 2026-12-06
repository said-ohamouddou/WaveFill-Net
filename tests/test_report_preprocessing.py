"""Shares of the prepared values that were measured, copied from a neighbour, or median."""
import pytest

import report_preprocessing as R


def check_sums(rows):
    for r in rows:
        assert r["native"] + r["neighbour"] + r["median"] == pytest.approx(1, abs=0.01), r


def test_helials_shares():
    rows = R.fill_shares("helials")
    assert len(rows) == 12
    r = next(r for r in rows if r["channel"] == "intensity" and r["wavelength"] == "905nm")
    assert r["native"] == pytest.approx(0.133, abs=0.001)
    check_sums(rows)


def test_titan_shares():
    rows = R.fill_shares("titan")
    assert len(rows) == 3 and {r["channel"] for r in rows} == {"intensity"}
    r = next(r for r in rows if r["wavelength"] == "532nm")
    assert r["native"] == pytest.approx(0.254, abs=0.001)
    check_sums(rows)
