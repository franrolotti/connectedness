# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/franrolotti/connectedness/compare/v0.1.0a0...HEAD
[0.1.0a0]: https://github.com/franrolotti/connectedness/releases/tag/v0.1.0a0


## [0.1.0a1] - 2026-05-15

### Changed
- README: added badges, references section, related-packages note.