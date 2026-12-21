from __future__ import annotations

import pandas as pd
import pytest

from connectedness import MHARConfig, rolling_spillover

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

from connectedness.plotting import plot_rolling_net, plot_rolling_tsi  # noqa: E402


@pytest.fixture()
def rolling(daily_var_panel: pd.DataFrame):  # type: ignore[no-untyped-def]
    return rolling_spillover(
        daily_var_panel, window=400, config=MHARConfig.fast_preset(), alpha=0.02
    )


def test_plot_rolling_tsi_accepts_result_series_frame_and_dict(rolling) -> None:  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    for obj in (rolling, rolling.tsi, rolling.tsi.to_frame()):
        ax = plot_rolling_tsi(obj)
        assert len(ax.get_lines()) == 1
        plt.close(ax.figure)
    ax = plot_rolling_tsi({"a": rolling, "b": rolling.tsi})
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b"]
    plt.close(ax.figure)


def test_plot_rolling_net_one_line_per_market_plus_zero(rolling) -> None:  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    ax = plot_rolling_net(rolling)
    assert len(ax.get_lines()) == rolling.net.shape[1] + 1
    plt.close(ax.figure)
