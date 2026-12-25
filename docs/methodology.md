# Methodology

This page documents the math implemented by `connectedness`. The notation
follows Diebold and Yilmaz (2012).

## 1. Realized measures

### Intraday price changes

Let $P_{t} \in \mathbb{R}^N$ be the vector of prices at intraday timestamp
$t$. By default the package uses price **differences**
$$r_t = P_t - P_{t-1}$$
(`price_differences`, `returns="diff"`), which, unlike ratio or log returns,
are well defined when prices are zero or negative, as in wholesale
electricity markets. Log returns $r_t = \log P_t - \log P_{t-1}$
(`log_returns`, `returns="log"`) and percentage returns
$r_t = P_t / P_{t-1} - 1$ (`pct_returns`, `returns="pct"`) are available for
strictly positive prices. Rows with non-finite changes are dropped.

Changes are computed on the whole, time-sorted series, not within each day.
The first change of day $d$ therefore spans the last observation of day
$d-1$ and the first observation of day $d$, and it is assigned to day $d$.
For hourly data this adds one overnight change per day to the realized
measures below.

Throughout this section "intraday returns" means whichever of these
transforms was selected.

### Realized (semi)covariance

Let $r_{d,t} \in \mathbb{R}^N$ be the vector of intraday returns on day $d$,
$t = 1, \dots, T_d$. Define $r^+_{d,t} = \max(r_{d,t}, 0)$ and
$r^-_{d,t} = \min(r_{d,t}, 0)$ componentwise.

- **Realized covariance**
  $$\mathrm{ReCov}_d = \sum_{t=1}^{T_d} r_{d,t} r_{d,t}^\top.$$
- **Realized variance** $\mathrm{ReVar}_d = \operatorname{diag}(\mathrm{ReCov}_d)$.
- **Positive / negative semicovariance**
  $$\mathrm{ReCov}^+_d = \sum_t \bigl(r^+_t r^{+\top}_t + r^+_t r^{-\top}_t\bigr),
    \quad
    \mathrm{ReCov}^-_d = \sum_t \bigl(r^-_t r^{-\top}_t + r^-_t r^{+\top}_t\bigr).$$

These satisfy $\mathrm{ReCov} = \mathrm{ReCov}^+ + \mathrm{ReCov}^-$ exactly.

## 2. PIT transform

For each measure series $\{x_t\}_{t=1}^T$, with average-rank empirical CDF
$F_n$, the PIT transform is
$$z_t = \Phi^{-1}\!\bigl(\operatorname{clip}(F_n(x_t),\, \epsilon,\, 1 - \epsilon)\bigr),$$
where $\Phi$ is the standard normal CDF and $\epsilon$ is a small constant
(default $10^{-6}$). The output is approximately standard normal by
construction, preserves ranks, and is invariant to monotone transformations.

Following Chanatásig-Niza, Ciarreta and Zárraga (2022), the canonical
pipeline applies the PIT to **every** realized series (`force_pit`, which
`SpilloverPipeline` applies automatically when no PIT step is called).
`auto_pit` is an opt-in extension that transforms only the series whose
normality is rejected by a chosen test.

## 3. MHAR-LASSO

Let $y_t$ be the (PIT-transformed) measure vector. The mixed-frequency HAR
design uses three lag blocks:

- daily: $y_{t-1}$,
- weekly: $\bar y^{(7)}_{t-1} = \frac{1}{7}\sum_{k=1}^{7} y_{t-k}$,
- monthly: $\bar y^{(30)}_{t-1} = \frac{1}{30}\sum_{k=1}^{30} y_{t-k}$.

We estimate
$$y_t = c + B_d\, y_{t-1} + B_w\, \bar y^{(7)}_{t-1} + B_m\, \bar y^{(30)}_{t-1} + u_t$$
jointly across equations via $\ell_1$-regularized multi-task least squares
(`sklearn.linear_model.MultiTaskLassoCV`). The residual covariance
$\Sigma = \frac{1}{T} \hat U^\top \hat U$ is the empirical second moment of
in-sample residuals.

### Choosing the LASSO penalty: cross-validation and time ordering

The penalty $\alpha$ is chosen by $K$-fold cross-validation over a grid
(`MHARConfig.alpha_grid`, $K$ = `cv_folds`). By default (`cv_strategy="kfold"`)
the folds are drawn with a shuffled `KFold`, which is what the original research
code does, so results replicate it.

Shuffling ignores the time order. A training fold usually contains observations
from after the validation fold, so information from the future leaks into the
choice of $\alpha$. With persistent series such as realized (co)variances,
neighbouring days are close substitutes, so the validation error is too
optimistic. Smaller penalties look better than they would out of sample, and the
chosen $\alpha$ tends to be too small, so the model is under-regularised. That
feeds into the implied VAR and so into the static index and the rolling TSI,
whose windows all use the full-sample $\alpha$.

`cv_strategy="timeseries"` uses `sklearn.model_selection.TimeSeriesSplit`
instead: the sample is cut into $K + 1$ consecutive blocks, and fold $k$ trains
on blocks $1, \dots, k$ and validates on block $k + 1$, so every validation
fold comes after its training data. It is not the default, so that existing
results stay reproducible. Comparing the $\alpha$ (`SpilloverResult.alpha`) and
the indices under both strategies shows how sensitive a given application is to
this choice.

### Implied VAR(30)

The MHAR is a restricted VAR in levels. Expanding the weekly and monthly
averages gives $y_t = c + \sum_{j=1}^{30} A_j\, y_{t-j} + u_t$ with

$$
A_j =
\begin{cases}
B_d + \tfrac{1}{7} B_w + \tfrac{1}{30} B_m, & j = 1,\\[2pt]
\tfrac{1}{7} B_w + \tfrac{1}{30} B_m, & 2 \le j \le 7,\\[2pt]
\tfrac{1}{30} B_m, & 8 \le j \le 30.
\end{cases}
$$

(`mhar_var_coefficients`; for general daily lag $d$ and windows $w, m$ the
blocks start at lag $d$.) Note that $\Phi_1 \equiv A_1$ is only the first-lag
coefficient, not a VAR(1) approximation of the full dynamics.

## 4. Generalized variance decomposition (KPS)

The moving-average representation $y_t = \sum_{h \ge 0} \Psi_h u_{t-h}$
follows from the recursion (`ma_coefficients`)

$$\Psi_0 = I, \qquad \Psi_h = \sum_{j=1}^{\min(h,\,30)} A_j\, \Psi_{h-j}.$$

At forecast horizon $H$, the Koop-Pesaran-Shin generalized FEVD is

$$
\theta_{ij}^{H} \;=\; \frac{\sigma_{jj}^{-1} \sum_{h=0}^{H-1} (e_i^\top \Psi_h \Sigma e_j)^2}
                              {\sum_{h=0}^{H-1} e_i^\top \Psi_h \Sigma \Psi_h^\top e_i}.
$$

The default is $H = 10$, as in Diebold and Yilmaz (2012); it is set with the
`horizon` argument of `static_spillover`, `rolling_spillover` and
`SpilloverPipeline`. Versions before 0.2 used only $\Psi_0 = I$ and
$\Psi_1 = A_1$, i.e. $H = 2$; pass `horizon=2` to reproduce them.

Row-normalize to obtain $\tilde\theta_{ij} = \theta_{ij} / \sum_k \theta_{ik}$,
so rows sum to 1.

## 5. Diebold-Yilmaz spillover indices

Let $\tilde\theta$ be the normalized $N \times N$ FEVD and define
$S_{ij} = 100\,\tilde\theta_{ij}$.

- **Total spillover index**
  $$\mathrm{TSI} = \frac{1}{N} \!\left( \sum_{i,j} S_{ij} - \sum_i S_{ii} \right)
                  = \frac{1}{N}\sum_{i \ne j} S_{ij}.$$
- **Directional FROM others**, asset $i$: $\sum_{j \ne i} S_{ij}$.
- **Directional TO others**, asset $i$: $\sum_{j \ne i} S_{ji}$.
- **NET directional**: TO − FROM.

The rolling spillover indices repeat the estimation on a rolling window of
fixed length $W$ (typical: 365 days), with the LASSO penalty $\alpha$ pinned
to the full-sample CV optimum for comparability across windows. The CV uses
the same configuration and design matrix as the static index, so with the
same `config` both use the same $\alpha$.

The MHAR design matrix is built once on the full sample and each window takes
$W$ consecutive rows of it: every regression uses exactly $W$ observations,
and the lagged regressors of a window's first rows come from the data that
precede the window. The first $d + \max(w, m) - 1$ observations (30 with the
defaults) only supply lags, so the first window ends at observation
$30 + W$. Each window reports the TSI, the directional TO / FROM and NET
spillovers, and the pairwise entries $S_{ij}$, indexed by the window's last
date.

## References

- Diebold, F. X. and Yilmaz, K. (2012). *Better to give than to receive:
  Predictive directional measurement of volatility spillovers*.
  International Journal of Forecasting 28(1), 57–66.
- Koop, G., Pesaran, M. H. and Potter, S. M. (1996). *Impulse response
  analysis in nonlinear multivariate models*. Journal of Econometrics
  74(1), 119–147.
- Pesaran, M. H. and Shin, Y. (1998). *Generalized impulse response
  analysis in linear multivariate models*. Economics Letters 58, 17–29.
