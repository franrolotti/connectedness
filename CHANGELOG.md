# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `MHARConfig.cv_strategy`: `"kfold"` (default, shuffled `KFold` as in the
  research code) or `"timeseries"` (`TimeSeriesSplit`, so every validation
  fold comes after its training data). The methodology notes explain how
  shuffled CV leaks future information into the choice of the LASSO penalty
  (#2).

### Fixed
- macOS: no more spurious `RuntimeWarning: divide by zero encountered in
  matmul` from the MHAR residuals with numpy < 2.3.5 linked against Apple
  Accelerate. The matmul runs under `np.errstate` and the residuals and
  `Sigma` are checked for finiteness instead, so a real overflow raises
  `FloatingPointError` (#16).

### Changed
- **Python 3.10 is no longer supported** (end of life October 2026):
  `requires-python = ">=3.11"`. Python 3.13 and 3.14 are now tested and
  listed in the classifiers (#15).

### Internal
- CI runs the test matrix on macOS again (#16).
- CI: test matrix is Python 3.11–3.14 on Ubuntu and macOS; a new job runs
  the tests against the lowest versions allowed by `pyproject.toml`
  (`uv --resolution lowest-direct`); the build job runs `twine check` and
  imports the wheel from a clean environment. Actions bumped to their
  Node 24 releases, and Dependabot keeps GitHub Actions and `uv.lock` up
  to date (#15).

## [0.4.0a1] - 2026-12-21

### Internal
- Removed the unused private module `connectedness._typing` (#14).
- Tests for `io` (CSV / Parquet loading, custom column names, error
  branches), `diagnostics` (every `decision=`, short series, n > 5000) and
  `SpilloverPipeline.auto_pit`. Branch coverage rises from 90% to 97%, and
  `fail_under = 90` in `[tool.coverage.report]` now fails CI if it drops
  below 90% (#14).

## [0.4.0a0] - 2026-12-21

### Added
- `RollingSpilloverResult`: `rolling_spillover` now returns the TSI together
  with the rolling directional TO / FROM, NET and pairwise spillovers, plus
  the `alpha`, `horizon` and `window` actually used (#8). These were already
  computed per window and then discarded.
- `SpilloverResult.alpha`: the LASSO penalty selected for the static index.
- `plotting.plot_rolling_net`: rolling NET spillover per market with a zero
  line. `plot_rolling_tsi` accepts a `RollingSpilloverResult`, a TSI `Series`
  or a dict of either, besides the old `"tsi"` DataFrame.

### Changed
- **Breaking:** `rolling_spillover` returns a `RollingSpilloverResult`
  instead of a single-column DataFrame, and `PipelineResult.rolling` maps
  measures to `RollingSpilloverResult`. Migrate `out["tsi"]` to `out.tsi`.
- **Numerical change:** `window` is now the number of observations in each
  regression. The MHAR lags are built once on the full sample and windows
  slice that design matrix, so lagged regressors use the data before the
  window. Previously the lags were built inside each window, which dropped
  the first 30 rows and estimated on `window - 30` observations. The rolling
  series now starts 30 rows later and its values change (#12).
- **Numerical change:** standalone `rolling_spillover` defaults to
  `MHARConfig()` instead of `MHARConfig.fast_preset()`, so it selects the
  same `alpha` as `static_spillover` on the same data (#12). Pass
  `config=MHARConfig.fast_preset()` for the previous behaviour.
- `SpilloverPipeline` reuses the static `alpha` for the rolling index instead
  of re-running the cross-validation.
- `rolling_spillover` raises `ValueError` if `window` is not a positive
  integer, exceeds the observations available after building the lags, or is
  not larger than the number of parameters per MHAR equation (a smaller
  window used to return all-NaN or degenerate spillovers).

## [0.3.0a0] - 2026-12-21

### Added
- `price_differences(prices)`: intraday price differences `P_t - P_{t-1}`,
  the behaviour previously exposed as `simple_returns`.
- `pct_returns(prices)`: percentage returns `P_t / P_{t-1} - 1`.
- `SpilloverPipeline(..., returns="diff" | "log" | "pct")` selects the
  price-change transform used by `compute_returns()`. The default `"diff"`
  keeps results identical to 0.2.x; unknown values raise `ValueError`.

### Changed
- `log_returns` and `pct_returns` (and `SpilloverPipeline(returns="log" | "pct")`)
  now raise `ValueError` when any non-missing price is zero or negative.
  Previously `log_returns` silently dropped those timestamps across every
  column, which could remove whole days and shift the MHAR lags, and
  `pct_returns` returned sign-inverted returns after a negative price. Use
  `price_differences` (`returns="diff"`, the default) for such prices.

### Deprecated
- `simple_returns` is a deprecated alias of `price_differences` and emits a
  `FutureWarning` (visible by default, unlike `DeprecationWarning`). Despite its name it computes differences, not
  simple returns; it will be removed in 1.0.0 and the name will not be
  reused. Migrate to `price_differences` (same output) or `pct_returns`.

### Documentation
- `methodology.md`, README and `index.md` describe the price-change
  transform correctly and document the overnight-boundary convention: the
  first change of each day spans the previous day's last observation and is
  assigned to the new day.

## [0.2.0a0] - 2026-12-02

### Added
- `horizon` argument (forecast horizon *H* of the generalized FEVD) for
  `static_spillover`, `rolling_spillover` and `SpilloverPipeline`.
  Default `DEFAULT_HORIZON = 10`, as in Diebold and Yilmaz (2012).
- `mhar_var_coefficients`: maps the MHAR daily/weekly/monthly blocks to the
  lag matrices `A_1, ..., A_30` of the implied restricted VAR(30).
- `ma_coefficients`: VAR(p) moving-average recursion `Psi_0, ..., Psi_{H-1}`.
- `fevd_from_fit`: generalized FEVD of an `MHARFit` at horizon *H*.
- `MHARFit.var_coefs` and `SpilloverResult.horizon` fields.

### Changed
- **Breaking (numerical):** spillover indices are now computed from the MA
  representation of the full implied VAR(30) at horizon *H* = 10. Earlier
  versions used `[I, Phi_1]`, i.e. *H* = 2 with only the first lag. Pass
  `horizon=2` to reproduce 0.1.x results exactly.
- `generalized_vd` is vectorized and validates the shapes of its inputs.
- **Breaking (API):** `MHARFit` gains a required `var_coefs` field (second
  position) and `SpilloverResult` a required `horizon` field. Only code that
  constructs these dataclasses directly is affected.

### Fixed
- `SpilloverResult.theta` now holds the raw KPS decomposition; it was
  previously a copy of `theta_normalized`.
- Removed the `polyfill.io` script from the docs configuration (compromised
  CDN).
- README and `docs/index.md` quickstarts referenced attributes that do not
  exist on `PipelineResult` (`result.tsi`, `result.rolling_tsi`); they now
  use `result.static[...]` / `result.rolling[...]` and `force_pit()`.

### Documentation
- `methodology.md` documents unconditional PIT as the canonical step and
  `auto_pit` as an opt-in extension.

## [0.1.0a2] - 2026-05-31

### Fixed
- `fit_mhar_fixed_alpha` now estimates the residual covariance as
  `residuals.T @ residuals / T` (uncentered, no ddof), matching
  `fit_mhar` and Chanatásig-Niza, Ciarreta & Zárraga (2022). Rolling
  and static spillovers now share the same Σ definition.

### Changed
- `SpilloverPipeline.fit_static` and `.run()` auto-apply `force_pit`
  when no PIT method was called explicitly, matching the paper's
  default of PIT-transforming every realized series. `auto_pit`
  remains available as an opt-in.

## [0.1.0a1] - 2026-05-15

### Changed
- README: added badges, references section, related-packages note.

## [0.1.0a0] - 2026-05-15

### Changed
- CI: added a committed `uv.lock` so `setup-uv` cache initialises without
  the "no uv.lock found" hard error that was failing every job.
- CI matrix dropped `macos-latest`; tests now run on `ubuntu-latest` only
  across Python 3.10, 3.11, 3.12.
- `scipy.stats.anderson` now called with `method="interpolate"` to silence
  the SciPy 1.17+ FutureWarning under `filterwarnings = ["error"]`.
- `pandas` added to mypy `ignore_missing_imports` to match the existing
  treatment of numpy/scipy/sklearn.

### Added
- Initial package scaffold extracted from the
  `volatility-spillovers-methodology` research repository.
- Realized covariance, positive/negative semicovariance and vech utilities.
- Probability-integral-transform (PIT) normality transform.
- Normality diagnostics (Jarque-Bera, Shapiro-Wilk, Anderson-Darling,
  D'Agostino K²) with an `auto-PIT` decision rule.
- Mixed-frequency HAR (MHAR) lag construction and `MultiTaskLassoCV` fit.
- Generalized variance decomposition (Koop-Pesaran-Shin).
- Static and rolling-window Diebold-Yilmaz spillover indices.
- `SpilloverPipeline` orchestrator.

[Unreleased]: https://github.com/franrolotti/connectedness/compare/v0.4.0a1...HEAD
[0.4.0a1]: https://github.com/franrolotti/connectedness/compare/v0.4.0a0...v0.4.0a1
[0.4.0a0]: https://github.com/franrolotti/connectedness/compare/v0.3.0a0...v0.4.0a0
[0.3.0a0]: https://github.com/franrolotti/connectedness/compare/v0.2.0a0...v0.3.0a0
[0.2.0a0]: https://github.com/franrolotti/connectedness/compare/v0.1.0a2...v0.2.0a0
[0.1.0a2]: https://github.com/franrolotti/connectedness/compare/v0.1.0a1...v0.1.0a2
[0.1.0a1]: https://github.com/franrolotti/connectedness/compare/v0.1.0a0...v0.1.0a1
[0.1.0a0]: https://github.com/franrolotti/connectedness/releases/tag/v0.1.0a0
