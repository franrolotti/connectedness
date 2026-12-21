# connectedness

`connectedness` is a Python package for measuring **volatility spillovers**
and **connectedness** across asset markets following Diebold and Yilmaz (2012),
with the Koop-Pesaran-Shin generalized variance decomposition and a
mixed-frequency HAR (MHAR) reduced-form dynamics.

## What it does

Starting from a panel of (intraday) asset prices, it computes:

1. **Intraday price changes** — price differences `P_t - P_{t-1}` (default,
   safe for zero or negative electricity prices), log returns or percentage
   returns, selected with `SpilloverPipeline(..., returns="diff" | "log" | "pct")`.
   `"log"` and `"pct"` require strictly positive prices.
2. **Realized measures** — daily realized covariance `ReCov`, positive and
   negative semicovariances `ReCov⁺` / `ReCov⁻`, and the diagonal `ReVar`.
3. **Diagnostics** — Jarque-Bera, Shapiro-Wilk, D'Agostino K², Anderson-Darling.
4. **PIT transform** — empirical CDF → inverse normal, applied to every
   series by default (`force_pit`); `auto_pit` optionally restricts it to
   series whose normality is rejected.
5. **MHAR-LASSO** — daily/weekly/monthly lag design + `MultiTaskLassoCV`.
6. **Spillovers** — generalized FEVD, total spillover index (TSI),
   directional FROM / TO, NET, and rolling-window variants.

## Quickstart

```python
import pandas as pd
from connectedness import SpilloverPipeline

prices = pd.read_parquet("prices.parquet")  # wide: time × markets

result = (
    SpilloverPipeline(prices, horizon=10)
    .compute_returns()
    .compute_realized_measures()
    .force_pit()
    .fit_static()
    .fit_rolling(window=365)
    .run()
)

result.static["revar"].tsi          # static TSI for realized variance
result.rolling["revar"].tsi         # rolling TSI time series
result.rolling["revar"].net         # rolling NET spillover per market
```

See **[Methodology](methodology.md)** for the formal definitions and the
**API** section for module-level docs.
