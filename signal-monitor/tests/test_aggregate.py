import pandas as pd
import pytest

from src.signals.aggregate import confluence, snapshot


def _res(trig: list[bool], note: str = "x") -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=len(trig))
    return pd.DataFrame({"triggered": trig, "value": 1.0, "note": note}, index=idx)


FAM = {"A": "momentum", "B": "momentum", "C": "trend"}


def test_same_family_counts_once_in_family_count():
    results = {"A": _res([False, True]), "B": _res([False, True]), "C": _res([False, False])}
    out = confluence(results, FAM, window=1)
    assert out["matched_count"].iloc[-1] == 2
    assert out["family_count"].iloc[-1] == 1


def test_different_families_both_count():
    results = {"A": _res([False, True]), "C": _res([False, True]), "B": _res([False, False])}
    out = confluence(results, FAM, window=1)
    assert out["matched_count"].iloc[-1] == 2
    assert out["family_count"].iloc[-1] == 2


def test_window_catches_trigger_from_previous_days():
    results = {"A": _res([True, False, False]), "C": _res([False, False, True])}
    assert confluence(results, FAM, window=1)["matched_count"].iloc[-1] == 1
    assert confluence(results, FAM, window=3)["matched_count"].iloc[-1] == 2


def test_snapshot_lists_matched_with_latest_trigger_date_in_window():
    results = {"A": _res([True, False, False]), "C": _res([False, False, True])}
    snap = snapshot(results, FAM, window=3, names={"A": "알파", "C": "감마"})
    assert snap["matched_count"] == 2
    assert snap["family_count"] == 2
    ids = {m["id"] for m in snap["matched"]}
    assert ids == {"A", "C"}
    a = next(m for m in snap["matched"] if m["id"] == "A")
    assert a["date"] == results["A"].index[0]
    assert a["name"] == "알파"


@pytest.mark.parametrize("bad", [0, 6])
def test_invalid_window_raises(bad):
    with pytest.raises(ValueError):
        confluence({"A": _res([True])}, FAM, window=bad)


def test_empty_results_raises():
    with pytest.raises(ValueError):
        confluence({}, FAM)
