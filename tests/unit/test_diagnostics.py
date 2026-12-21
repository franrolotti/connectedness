from __future__ import annotations

import numpy as np
import pandas as pd

from connectedness import normality_report


def test_normality_report_flags_skewed_distribution() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "gauss": rng.normal(size=2000),
            "expo": rng.exponential(size=2000),
        }
    )
    report = normality_report(df, alpha=0.01, decision="jarque_bera")
    assert not report.loc["gauss", "should_pit"]
    assert report.loc["expo", "should_pit"]


def test_normality_report_columns_present() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200)})
    report = normality_report(df)
    for col in ["mean", "std", "skew", "ex_kurtosis", "jb_p", "should_pit"]:
        assert col in report.columns


def test_normality_report_rejects_unknown_decision() -> None:
    import pytest

    df = pd.DataFrame({"x": np.zeros(20)})
    with pytest.raises(ValueError, match="decision must be one of"):
        normality_report(df, decision="kolmogorov")


def test_normality_report_short_series_is_not_flagged() -> None:
    df = pd.DataFrame({"short": [1.0, 2.0, 3.0, np.nan, 50.0]})
    report = normality_report(df)
    assert report.loc["short", "n"] == 4
    assert not report.loc["short", "should_pit"]


def test_normality_report_skips_shapiro_above_5000_obs() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"expo": rng.exponential(size=5001)})

    jb = normality_report(df, decision="jarque_bera")
    sw = normality_report(df, decision="shapiro")

    assert np.isnan(jb.loc["expo", "sw_p"])
    assert jb.loc["expo", "should_pit"]
    # Shapiro is not computed for n > 5000, so it can never trigger PIT.
    assert not sw.loc["expo", "should_pit"]


def test_normality_report_dagostino_decision() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"gauss": rng.normal(size=2000), "expo": rng.exponential(size=2000)})
    report = normality_report(df, alpha=0.01, decision="dagostino")
    assert not report.loc["gauss", "should_pit"]
    assert report.loc["expo", "should_pit"]


def test_needs_pit_matches_report() -> None:
    from connectedness import needs_pit

    rng = np.random.default_rng(0)
    assert needs_pit(pd.Series(rng.exponential(size=1000)), alpha=0.01, test="shapiro")
    assert not needs_pit(pd.Series(rng.normal(size=1000)), alpha=0.01)
