# Methodology

This page documents the math implemented by `connectedness`. The notation
follows Diebold and Yilmaz (2012).

## 1. Realized measures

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

## 3. MHAR-LASSO

Let $y_t$ be the (PIT-transformed) measure vector. The mixed-frequency HAR
design uses three lag blocks:

- daily: $y_{t-1}$,
- weekly: $\bar y^{(7)}_{t-1} = \frac{1}{7}\sum_{k=1}^{7} y_{t-k}$,
- monthly: $\bar y^{(30)}_{t-1} = \frac{1}{30}\sum_{k=1}^{30} y_{t-k}$.

We estimate
$$y_t = c + B_d\, y_{t-1} + B_w\, \bar y^{(7)}_{t-1} + B_m\, \bar y^{(30)}_{t-1} + u_t$$
jointly across equations via $\ell_1$-regularized multi-task least squares
(`sklearn.linear_model.MultiTaskLassoCV`). The collapsed VAR(1)-equivalent
companion matrix is
$$\Phi_1 = B_d + \tfrac{1}{7} B_w + \tfrac{1}{30} B_m,$$
and the residual covariance $\Sigma = \frac{1}{T} \hat U^\top \hat U$ is
the empirical second moment of in-sample residuals.

## 4. Generalized variance decomposition (KPS)

For an MA representation with coefficient matrices $A_0, A_1, \dots, A_{H-1}$
(here we use $A_0 = I$ and $A_1 = \Phi_1$), the Koop-Pesaran-Shin generalized
FEVD is

$$
\theta_{ij}^{H} \;=\; \frac{\sigma_{jj}^{-1} \sum_{h=0}^{H-1} (e_i^\top A_h \Sigma e_j)^2}
                              {\sum_{h=0}^{H-1} e_i^\top A_h \Sigma A_h^\top e_i}.
$$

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

The rolling spillover index repeats the estimation on a rolling window of
fixed length (typical: 365 days), with the LASSO penalty $\alpha$ pinned
to the full-sample CV optimum for comparability across windows.

## References

- Diebold, F. X. and Yilmaz, K. (2012). *Better to give than to receive:
  Predictive directional measurement of volatility spillovers*.
  International Journal of Forecasting 28(1), 57–66.
- Koop, G., Pesaran, M. H. and Potter, S. M. (1996). *Impulse response
  analysis in nonlinear multivariate models*. Journal of Econometrics
  74(1), 119–147.
- Pesaran, M. H. and Shin, Y. (1998). *Generalized impulse response
  analysis in linear multivariate models*. Economics Letters 58, 17–29.
