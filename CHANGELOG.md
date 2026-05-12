# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- CI matrix dropped `macos-latest`; tests now run on `ubuntu-latest` only
  across Python 3.10, 3.11, 3.12.
- `mypy` configuration relaxed from `strict = true` to a pragmatic subset
  (still enforces typed defs and generics) so the pandas-stubs `Any`-return
  noise doesn't drown signal.
- `scipy` minimum bumped to `1.17`; `anderson(..., method="interpolate")`
  is now passed explicitly to silence the SciPy 1.19 deprecation.

### Added
- `pandas-stubs` in the `dev` extra for typed pandas calls.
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

[Unreleased]: https://github.com/franrolotti/connectedness/compare/HEAD...HEAD
