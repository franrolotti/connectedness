"""High-level orchestration: prices → realized measures → PIT → spillovers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

import pandas as pd

from .diagnostics import normality_report
from .mhar import MHARConfig
from .realized import RealizedMeasures, compute_realized_measures
from .returns import ReturnTransform, _check_transform, _price_changes
from .spillover import (
    DEFAULT_HORIZON,
    RollingSpilloverResult,
    SpilloverResult,
    check_horizon,
    rolling_spillover,
    static_spillover,
)
from .transforms import pit_transform

Measure = Literal["revar", "recov", "recov_pos", "recov_neg"]


class _RollingKwargs(TypedDict):
    window: int
    n_jobs: int
    progress: bool


@dataclass(frozen=True)
class PipelineResult:
    """Bundle of pipeline outputs."""

    measures: RealizedMeasures
    transformed: dict[str, pd.DataFrame]
    static: dict[str, SpilloverResult]
    rolling: dict[str, RollingSpilloverResult]


class SpilloverPipeline:
    """Chained, sklearn-style orchestrator for the full spillover workflow.

    Example
    -------
    >>> result = (
    ...     SpilloverPipeline(prices)
    ...     .compute_returns()
    ...     .compute_realized_measures()
    ...     .force_pit()
    ...     .fit_static()
    ...     .fit_rolling(window=365)
    ...     .run()
    ... )

    If no PIT method is called before ``fit_static``/``run``, the pipeline
    applies :meth:`force_pit` automatically. This matches Chanatásig-Niza,
    Ciarreta and Zárraga (2022), who PIT every realized series. Use
    :meth:`auto_pit` to opt in to the selective variant.

    ``horizon`` sets the forecast horizon of the generalized FEVD used by
    both the static and rolling indices (default 10, as in Diebold and
    Yilmaz 2012).

    ``returns`` selects the intraday price-change transform applied by
    :meth:`compute_returns`: ``"diff"`` (default, ``P_t - P_{t-1}``, see
    :func:`~connectedness.returns.price_differences`), ``"log"``
    (:func:`~connectedness.returns.log_returns`) or ``"pct"``
    (:func:`~connectedness.returns.pct_returns`). Differences are the
    default because electricity prices can be zero or negative; ``"log"``
    and ``"pct"`` require strictly positive prices and raise ``ValueError``
    otherwise.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        *,
        measures: tuple[Measure, ...] = ("revar", "recov", "recov_pos", "recov_neg"),
        config: MHARConfig | None = None,
        horizon: int = DEFAULT_HORIZON,
        returns: ReturnTransform = "diff",
    ) -> None:
        check_horizon(horizon)
        _check_transform(returns)
        self._prices = prices
        self._returns: ReturnTransform = returns
        self._horizon = horizon
        self._measure_names: tuple[Measure, ...] = measures
        self._config = config or MHARConfig()
        self._rets: pd.DataFrame | None = None
        self._realized: RealizedMeasures | None = None
        self._transformed: dict[str, pd.DataFrame] = {}
        self._static: dict[str, SpilloverResult] = {}
        self._rolling: dict[str, RollingSpilloverResult] = {}
        self._rolling_kwargs: _RollingKwargs | None = None

    def compute_returns(self) -> SpilloverPipeline:
        """Compute intraday price changes with the transform chosen by ``returns``."""
        self._rets = _price_changes(self._prices, self._returns)
        return self

    def compute_realized_measures(self) -> SpilloverPipeline:
        if self._rets is None:
            self.compute_returns()
        assert self._rets is not None
        self._realized = compute_realized_measures(self._rets)
        return self

    def _measure(self, name: Measure) -> pd.DataFrame:
        if self._realized is None:
            self.compute_realized_measures()
        assert self._realized is not None
        return getattr(self._realized, name)

    def auto_pit(self, *, alpha: float = 0.05, test: str = "jarque_bera") -> SpilloverPipeline:
        """Apply PIT only to measures whose normality is rejected at level ``alpha``."""
        for name in self._measure_names:
            df = self._measure(name)
            report = normality_report(df, alpha=alpha, decision=test)
            to_transform = report.index[report["should_pit"]].tolist()
            if not to_transform:
                self._transformed[name] = df
                continue
            transformed = df.copy()
            transformed[to_transform] = pit_transform(df[to_transform])
            self._transformed[name] = transformed
        return self

    def force_pit(self) -> SpilloverPipeline:
        """Apply PIT unconditionally to every column of every measure."""
        for name in self._measure_names:
            self._transformed[name] = pit_transform(self._measure(name))
        return self

    def fit_static(self) -> SpilloverPipeline:
        if not self._transformed:
            self.force_pit()
        for name in self._measure_names:
            df = self._transformed.get(name, self._measure(name))
            self._static[name] = static_spillover(df, self._config, horizon=self._horizon)
        return self

    def fit_rolling(
        self,
        window: int = 365,
        *,
        n_jobs: int = 1,
        progress: bool = False,
    ) -> SpilloverPipeline:
        self._rolling_kwargs = {"window": window, "n_jobs": n_jobs, "progress": progress}
        return self

    def run(self) -> PipelineResult:
        if self._realized is None:
            self.compute_realized_measures()
        if not self._transformed:
            self.force_pit()
        if not self._static:
            self.fit_static()
        if self._rolling_kwargs is not None and not self._rolling:
            for name in self._measure_names:
                df = self._transformed.get(name, self._measure(name))
                self._rolling[name] = rolling_spillover(
                    df,
                    config=self._config,
                    alpha=self._static[name].alpha,
                    horizon=self._horizon,
                    **self._rolling_kwargs,
                )
        assert self._realized is not None
        return PipelineResult(
            measures=self._realized,
            transformed=dict(self._transformed),
            static=dict(self._static),
            rolling=dict(self._rolling),
        )


__all__ = ["PipelineResult", "SpilloverPipeline"]
