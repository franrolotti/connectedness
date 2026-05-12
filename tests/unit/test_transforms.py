from __future__ import annotations

import numpy as np
import pandas as pd

from connectedness import pit_transform


def test_pit_output_is_approximately_standard_normal() -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.exponential(size=2000), "b": rng.uniform(size=2000)})
    z = pit_transform(x)
    assert abs(z["a"].mean()) < 0.1
    assert abs(z["b"].mean()) < 0.1
    assert abs(z["a"].std(ddof=1) - 1.0) < 0.1
    assert abs(z["b"].std(ddof=1) - 1.0) < 0.1


def test_pit_preserves_ranks() -> None:
    x = pd.Series([1.0, 5.0, 3.0, 2.0, 4.0])
    z = pit_transform(x.to_frame("x"))["x"]
    np.testing.assert_array_equal(np.argsort(z.values), np.argsort(x.values))


def test_pit_preserves_nans() -> None:
    x = pd.Series([1.0, np.nan, 2.0, np.nan, 3.0])
    z = pit_transform(x.to_frame("x"))["x"]
    assert z.isna().tolist() == x.isna().tolist()
