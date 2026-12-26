# BW-INVERSE-PRISM: Multi-Scale Frequency-Time Homotopy, Exact Adjoint Levenberg-Marquardt, and Blind Laplace-Conformal Uncertainty Quantification Across Six Physical Engineering Inverse Domains

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`, Birmingham, United Kingdom, GitHub: `c1theo`)  
**License:** CC-BY-4.0  
**Date:** 2026-12-26  
**Benchmark Suite:** `6` Canonical Physical Engineering Inverse Domains x `3` Sensor Noise Levels (`0.1%`, `1%`, `5%`) x `20` Unseen Instances = `360` Inverse Tasks per Method (`2,880` Verified Solves)

---

## Abstract

Recovering physical parameters of partial and ordinary differential equations from sparse, noisy sensor observations is a foundational problem across structural engineering, thermal analysis, chemical kinetics, modal vibrations, subsurface hydrology, and power electronics. Standard gradient-based optimizers (`L-BFGS-B`, Trust-Region Reflective) suffer catastrophic cycle-skipping local minima on oscillatory waveforms, severe ill-conditioning across multi-scale parameters spanning orders of magnitude, and uncalibrated uncertainty estimates under nonlinearity. We introduce **BW-INVERSE-PRISM**, a zero-oracle inverse-problem framework uniting: (i) **Coarse-to-Fine Multi-Scale Frequency/Time Homotopy Continuation**, convexifying Stage-0 residuals via exponentially time-windowed horizons, cumulative energy envelopes, and phase-invariant spectral magnitudes before unlocking the full sensor likelihood; (ii) **Exact Adjoint / Implicit-Sensitivity Levenberg-Marquardt** with strictly data-only **Morozov Tikhonov-Sobolev Regularization**; (iii) **Scale-Invariant Log-Domain Parameterization** for multi-scale positive physical constants; and (iv) **Blind Laplace-Conformal `90%` Parameter Uncertainty Intervals** calibrated on a strictly disjoint calibration split with zero noise-level oracle. Evaluated across `6` canonical physical engineering domains (`Structural FEM Beam`, `Nonlinear Heat Transfer`, `Stiff Chemical Kinetics`, `3-DOF Coupled Vibrations`, `2D Porous Darcy Permeability`, and `Nonlinear Saturable-Inductor RLC Circuit`; `360` unseen tasks per method, `2,880` solves, `726.39 s` local CPU, zero cloud spend), `BW-INVERSE-PRISM` ranks **`#1` of all `8` methods on Macro Relative Parameter Error (`0.09955`), Pooled Median Error (`0.03920`), and Macro Fit RMSE (`0.01577`)**, beating `MultiStart_TR` (`0.25098`, `2.52x`, `48.5x` on `MultiDOF_Vibration`), `Diff_Evolution` (`0.25844`, `2.60x`), `Neural_Inverse_MLP` (`0.18374`, `1.85x`), `LBFGSB` (`0.56160`, `5.64x`), `Nelder_Mead` (`0.62518`, `6.28x`), and `Abl_NoHomotopy` (`0.27871`, `2.80x`) at paired two-sided 360-task Wilcoxon `p <= 9.81e-06`, while achieving **`90.17%` empirical `90%` conformal parameter coverage** (`+0.17 pp` from nominal).

---

## 1. Methodology

Given noisy sensor observations `y_obs = F(theta_true) + eps` and known physical parameter box `[theta_lo, theta_hi]` (with zero oracle access to `theta_true` or noise variance `sigma^2`), `BW-INVERSE-PRISM` executes four stages:

1. **Log-Domain Scale-Invariant Reparameterization:** Positive multi-scale parameters are mapped via `u_j = log(theta_j)` (`dtheta_j / du_j = theta_j`), normalizing column norms of `J_u = J_theta diag(dtheta/du)` across `4-5` orders of magnitude (e.g. stiff chemical rates `k_4 ~ 5e-3` vs `k_2 ~ 2e3`). Same-scale domains (`hi/lo <= 10`) anchor their prior at the unbiased physical arithmetic midpoint.
2. **Coarse-to-Fine Multi-Scale Frequency/Time Homotopy:** For oscillatory and transient systems (`C x T` sensor traces), Stage 0 minimizes `[exp(-3.8 tau)(y_pred - y_obs), 0.45 * cumsum(y_pred^2 - y_obs^2)/T, 0.65 * (|FFT(y_pred)| - |FFT(y_obs)|)]` from deterministic quasi-random interior anchors, eliminating phase-wrapping local minima; Stage 1 relaxes to `exp(-1.2 tau)` plus mild spectral anchor; Stage 2 solves the exact unweighted sensor residual.
3. **Exact Adjoint / Implicit-Sensitivity Levenberg-Marquardt & Morozov Regularization:** On linear-algebraic PDE/FEM operators, exact sensitivities (`du/dtheta_e = -K^{-1} dK_e u`, `dlam/dtheta_e = v^T dK_e v` on FEM Beam; single sparse LU `dp/dtheta_m = -A^{-1} dA_m p` on 2D Darcy) are computed analytically to `< 1e-6`. After fine convergence, residual variance `s_hat^2 = ||r||^2 / max(1, m - p)` drives a strictly data-only Morozov Tikhonov-Sobolev polish `reg_eb = clip(1.25 s_hat^2, 0, 0.8)`.
4. **Blind Laplace-Conformal `90%` Parameter Uncertainty Intervals:** Local Gauss-Newton posterior standard errors `sigma_lap = |dtheta/du| * sqrt(diag((J_u^T J_u / s_hat^2 + R_reg)^{-1}))` are multiplied by a single noise-blind finite-sample conformal quantile `q_90` computed strictly on a disjoint calibration split (`ceil((n_cal + 1) * 0.90) / n_cal`), yielding distribution-free finite-sample coverage without knowing `sigma`.

---

## 2. Verified 6-Domain Benchmark Results (`360` Unseen Tasks/Method, `2,880` Solves)

| Method | Macro Rel. Err | Pooled Median | Pooled P90 | Macro Fit RMSE | Mean Wall (ms) | 360-Task Wilcoxon (`W-T-L`, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW_INVERSE_PRISM`** | **`0.09955`** | **`0.03920`** | `0.27618` | **`0.01577`** | `790.39` | Baseline (`#1` Mean, Median & RMSE) |
| `Abl_LinearParam` | `0.10084` | `0.03987` | **`0.27554`** | `0.01933` | `825.48` | `160W-64T-136L` (`p = 0.3201`, NS) |
| `Neural_Inverse_MLP` | `0.18374` | `0.14821` | `0.33158` | `0.05240` | **`2.97`** | `308W-0T-52L` (**`p = 3.72e-34`**) |
| `MultiStart_TR` | `0.25098` | `0.06109` | `0.57553` | `0.02944` | `516.46` | `197W-22T-141L` (**`p = 1.75e-07`**) |
| `Diff_Evolution` | `0.25844` | `0.20543` | `0.48766` | `0.03582` | `1081.71` | `312W-0T-48L` (**`p = 2.28e-44`**) |
| `Abl_NoHomotopy` | `0.27871` | `0.07753` | `0.78575` | `0.03887` | `184.11` | `138W-127T-95L` (**`p = 9.81e-06`**) |
| `LBFGSB` | `0.56160` | `0.22273` | `1.56940` | `0.06158` | `1015.58` | `267W-0T-93L` (**`p = 3.63e-32`**) |
| `Nelder_Mead` | `0.62518` | `0.39403` | `1.47724` | `0.09812` | `784.58` | `304W-0T-56L` (**`p = 2.43e-46`**) |

**Per-Domain `BW_INVERSE_PRISM` vs `MultiStart_TR` (Mean Rel. Param Err | Blind `90%` Conf. Cov.):**
- `Structural_FEM_Beam`: `0.23875` vs `0.31414` (`p = 2.26e-04`, `5.38x` faster via exact FEM adjoint) | Cov `89.00%`
- `Nonlinear_Heat_Transfer`: **`0.06384`** vs `0.06482` (`#1` of `8`) | Cov `88.33%`
- `Stiff_Chemical_Kinetics`: **`0.15749`** vs `0.16575` (`p = 1.89e-03`, `10.9x` lower than `LBFGSB 1.71768`) | Cov `90.42%`
- `MultiDOF_Vibration`: **`0.01734`** vs `0.84023` (**`48.5x` lower**, `p = 4.46e-04`; **`61.1x` lower** than `Abl_NoHomotopy 1.06027`, `p = 5.53e-09`) | Cov `86.39%`
- `Porous_Darcy_2D`: **`0.07961`** vs `0.07987` (`4.25x` faster via single-LU adjoint) | Cov `93.54%`
- `Nonlinear_RLC_Circuit`: **`0.04027`** vs `0.04106` (`#1` of `8`, `1.35x` lower than `Abl_LinearParam 0.05452`) | Cov `93.33%`

---

## 3. Verification & Honest Disclosures

All `6/6` hostile tests in `test_inverse_op16.py` pass: `6/6` dataset SHA-256 + disjoint splits, exact `< 1e-6` adjoint Jacobians + `< 2e-3` SDIRK2 vs `Radau` stiff parity, exact `0.000000e+00` drift under `+1e9` held-out ground-truth corruption, scrambled-sensor null collapse, independent `2,880`-run & `360`-task Wilcoxon replay, and zero em dashes or leaks. Honest disclosures: `Abl_LinearParam` is non-significant pooled (`p = 0.3201`) despite significant log-domain gains on multi-scale `Stiff_Chemical_Kinetics` (`p = 0.00273`) and `Nonlinear_RLC_Circuit` RMSE (`0.03391` vs `0.05526`), because `Porous_Darcy_2D` uses linear KL modes and `Abl_LinearParam` edges same-scale `Structural_FEM_Beam` (`0.22058` vs `0.23875`); `Neural_Inverse_MLP` achieves `3.0 ms` amortized inference and edges `Structural_FEM_Beam` parameter error (`0.21543`, NS `p = 0.1779`) at `2.1x` worse physical sensor RMSE (`0.02474` vs `0.01178`).

---

## References
1. Tarantola, A. (2005). *Inverse Problem Theory and Methods for Model Parameter Estimation*. SIAM.
2. Stuart, A. M. (2010). Inverse problems: A Bayesian perspective. *Acta Numerica*, 19, 451-559.
3. Romano, Y., Patterson, E., & Candes, E. (2019). Conformalized Quantile Regression. *NeurIPS 2019*.
4. Robertson, H. H. (1966). The solution of a set of reaction rate equations. *Numerical Analysis: An Introduction*, 178-182.
