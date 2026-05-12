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
