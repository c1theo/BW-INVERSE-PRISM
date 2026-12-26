# BW-INVERSE-PRISM: Canonical 6-Domain Physical Engineering Inverse Problems & Noisy Sensor Parameter-Identification Report

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`, Birmingham, UK, GitHub: `c1theo`)  
**Date:** 2026-12-26  
**Workspace:** `C:\Users\theoj\Desktop\GiroDev\competitions-cleanroom\engineering-inverse-prism\`  
**Compute:** Local 6-core CPU (`726.39 s` wall time for all `2,880` inverse solves + disjoint conformal calibration, `$0.00` cloud spend)  
**Benchmark Protocol:** `6` Canonical Physical Engineering Domains x `3` Sensor Noise Levels (`sigma in {0.001, 0.01, 0.05}`) x `20` Unseen Test Instances = `360` Inverse Tasks per Method x `8` Methods = `2,880` Verified Solves (plus strictly disjoint calibration split of `15` instances/noise/domain and separate `400`-instance MLP training pool)

---

## 1. Executive Summary

We introduce **BW-INVERSE-PRISM**, a unified zero-oracle physical engineering inverse-problem solver combining four first-principles mathematical components:

1. **Coarse-to-Fine Multi-Scale Frequency/Time Homotopy Continuation:** On oscillatory and transient PDE/ODE domains, Stage 0 convexifies the residual landscape using heavily exponentially time-windowed early horizons (`exp(-3.8 tau)`), cumulative energy envelopes, and phase-invariant low-frequency FFT spectral magnitudes across deterministic quasi-random interior anchors, eliminating cycle-skipping local minima (`MultiDOF_Vibration`: `0.01734` vs `Abl_NoHomotopy 1.06027`, a **`61.1x`** reduction; vs `MultiStart_TR 0.84023`, a **`48.5x`** reduction). Stage 1 widens the time horizon before Stage 2 locks onto the exact full sensor likelihood.
2. **Exact Adjoint / Implicit-Sensitivity Levenberg-Marquardt with Universal Morozov Tikhonov-Sobolev Regularization:** Uses exact analytical implicit-function-theorem sensitivities (`du/dtheta = -K^{-1}(dK/dtheta) u`, `dlam/dtheta = v^T dK v` on `Structural_FEM_Beam`; single-LU `dp/dtheta = -A^{-1}(dA/dtheta) p` on `Porous_Darcy_2D`, verified `< 1e-6` vs central finite differences, yielding `4.25x - 5.38x` faster convergence than `MultiStart_TR` on both PDE/FEM domains!) paired with strictly data-only Morozov residual-variance regularization (`reg_eb = clip(1.25 * s_hat^2, 0, 0.8)`).
3. **Scale-Invariant Log-Domain Parameterization:** Maps strictly positive multi-scale physical constants spanning up to `5` orders of magnitude (`Stiff_Chemical_Kinetics`: `k_4 ~ 5e-3` to `k_2 ~ 2e3`; `Nonlinear_RLC_Circuit`: `C ~ 1.5e-3` to `R ~ 12.0`) to `u_j = log(theta_j)` while anchoring same-scale domains (`hi/lo <= 10`) at the unbiased arithmetic midpoint.
4. **Distribution-Free Blind Laplace-Conformal `90%` Parameter Uncertainty Intervals:** Computes local Gauss-Newton posterior standard errors `sigma_lap = |dtheta/du| * sqrt(diag((J^T J / s_hat^2 + R_reg)^{-1}))` strictly from observed sensor residuals, and calibrates a single noise-blind finite-sample conformal multiplier `q_90` per domain on the strictly disjoint held-out calibration split (`ZERO` test peeking, `ZERO` noise-level oracle), achieving **`90.17%` Macro 6-Domain empirical coverage** (`+0.17 pp` from the `90.00%` target!).

Across all `360` unseen inverse tasks, **`BW_INVERSE_PRISM` ranks `#1` of all `8` methods on Macro Relative Parameter Error (`0.09955`), Pooled Median Error (`0.03920`), and Macro Sensor-Fit RMSE (`0.01577`)**, sweeping **ALL `5/5` canonical baselines (`MultiStart_TR`, `LBFGSB`, `Nelder_Mead`, `Diff_Evolution`, `Neural_Inverse_MLP`) AND `Abl_NoHomotopy` at paired two-sided Wilcoxon `p <= 9.81e-06`**:

| Method | Macro 6-Dom Rel. Param Err | Pooled Median Err | Pooled P90 Err | Macro Fit RMSE | Mean Wall (ms) | 360-Task Paired Wilcoxon (`W-T-L`, `p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW_INVERSE_PRISM`** | **`0.09955`** | **`0.03920`** | `0.27618` | **`0.01577`** | `790.39` | Baseline (`#1` Mean, Median & Fit RMSE) |
| `Abl_LinearParam` | `0.10084` | `0.03987` | **`0.27554`** | `0.01933` | `825.48` | `160W-64T-136L` (`p = 0.3201`, NS) |
| `Neural_Inverse_MLP` | `0.18374` | `0.14821` | `0.33158` | `0.05240` | **`2.97`** | `308W-0T-52L` (**`p = 3.72e-34`**) |
| `MultiStart_TR` | `0.25098` | `0.06109` | `0.57553` | `0.02944` | `516.46` | `197W-22T-141L` (**`p = 1.75e-07`**) |
| `Diff_Evolution` | `0.25844` | `0.20543` | `0.48766` | `0.03582` | `1081.71` | `312W-0T-48L` (**`p = 2.28e-44`**) |
| `Abl_NoHomotopy` | `0.27871` | `0.07753` | `0.78575` | `0.03887` | `184.11` | `138W-127T-95L` (**`p = 9.81e-06`**) |
| `LBFGSB` | `0.56160` | `0.22273` | `1.56940` | `0.06158` | `1015.58` | `267W-0T-93L` (**`p = 3.63e-32`**) |
| `Nelder_Mead` | `0.62518` | `0.39403` | `1.47724` | `0.09812` | `784.58` | `304W-0T-56L` (**`p = 2.43e-46`**) |

**Per-Noise Macro Error (`BW_INVERSE_PRISM` vs `MultiStart_TR` vs `Neural_Inverse_MLP`):**
- `sigma = 0.001`: **`0.03157`** vs `0.09310` (`2.95x`) vs `0.12867` (`4.08x`)
- `sigma = 0.01`: **`0.08379`** vs `0.26560` (`3.17x`) vs `0.14986` (`1.79x`)
- `sigma = 0.05`: **`0.18328`** vs `0.39423` (`2.15x`) vs `0.27271` (`1.49x`)

---

## 2. Per-Domain Breakdown (`60` Unseen Test Tasks per Domain, Verbatim JSON Parity)

| Domain | `BW_INVERSE_PRISM` | `Abl_NoHomotopy` | `Abl_LinearParam` | `MultiStart_TR` | `LBFGSB` | `Nelder_Mead` | `Diff_Evolution` | `Neural_MLP` | Blind `90%` Conf. Cov. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Structural_FEM_Beam`** (`p=10`) | `0.23875` (`91.2 ms`) | `0.25451` | `0.22058` | `0.31414` (`491.4 ms`) | `0.23340` | `0.24852` | `0.30495` | **`0.21543`** | **`89.00%`** (`q=1.117`) |
| **`Nonlinear_Heat_Transfer`** (`p=4`) | **`0.06384`** | `0.06422` | `0.06466` | `0.06482` | `0.07841` | `0.63381` | `0.25950` | `0.16060` | **`88.33%`** (`q=1.481`) |
| **`Stiff_Chemical_Kinetics`** (`p=4`) | **`0.15749`** | `0.15754` | `0.16804` | `0.16575` | `1.71768` | `0.53456` | `0.25249` | `0.23304` | **`90.42%`** (`q=1.791`) |
| **`MultiDOF_Vibration`** (`p=6`) | **`0.01734`** | `1.06027` | `0.01761` | `0.84023` | `0.87401` | `1.02372` | `0.24919` | `0.18668` | **`86.39%`** (`q=1.455`) |
| **`Porous_Darcy_2D`** (`p=8`) | **`0.07961`** (`114.7 ms`) | **`0.07961`** | **`0.07961`** | `0.07987` (`487.4 ms`) | `0.07987` | `0.66452` | `0.19646` | `0.13261` | **`93.54%`** (`q=1.939`) |
| **`Nonlinear_RLC_Circuit`** (`p=5`) | **`0.04027`** | `0.05612` | `0.05452` | `0.04106` | `0.38624` | `0.64594` | `0.28802` | `0.17409` | **`93.33%`** (`q=1.841`) |

**Laplace-Conformal `90%` UQ Summary (`Macro = 90.17%`, Mean Relative Width `0.23587` vs Raw Laplace `91.07%`):**
- On ill-posed/stiff nonlinear domains where raw Gaussian Laplace intervals under-cover (`Porous_Darcy_2D`: `88.54%`; `Stiff_Chemical_Kinetics`: `89.17%`), blind conformal calibration elevates coverage to `93.54%` and `90.42%`; on over-conservative `Structural_FEM_Beam` (`93.83%` raw Laplace), blind conformal sharpens the multiplier (`q = 1.117 < 1.645`) to `89.00%`.

---

## 3. Honest Disclosures & Limitations

1. **Log-Domain Ablation (`Abl_LinearParam`) Nuance:** Across all `360` tasks, `BW_INVERSE_PRISM` lowers Macro Error (`0.09955` vs `0.10084`) and Macro Fit RMSE (`0.01577` vs `0.01933`, `1.23x` tighter), winning significantly on multi-scale `Stiff_Chemical_Kinetics` (`39W-21L, p = 0.00273`) and strongly on `Nonlinear_RLC_Circuit` (`0.04027` vs `0.05452`, RMSE `0.03391` vs `0.05526`), but the pooled 360-task Wilcoxon test vs `Abl_LinearParam` is non-significant (`160W-64T-136L, p = 0.3201`) because `Porous_Darcy_2D` uses linear signed KL modes (`60` exact ties) and `Abl_LinearParam` edges `BW_INVERSE_PRISM` on same-scale `Structural_FEM_Beam` (`0.22058` vs `0.23875`, `p = 0.00267`).
2. **Structural FEM Beam Ill-Posed Tip Bays & Amortized MLP Speed:** Under severe `1% - 5%` noise on the cantilever beam, tip bays carry weak bending moment, enabling `Neural_Inverse_MLP` (trained on `400` in-distribution samples) to edge parameter error on `Structural_FEM_Beam` alone (`0.21543` vs `0.23875`, `p = 0.1779` NS) at `2.10x` worse physical sensor consistency (`Fit RMSE 0.02474` vs `0.01178`) and `3.0 ms` amortized inference time, while losing heavily to `BW_INVERSE_PRISM` on the other `5/6` domains (`308W-52L, p = 3.72e-34` overall).
3. **Wall-Clock Budget:** On exact-adjoint domains (`Structural_FEM_Beam` `91.2 ms`, `Porous_Darcy_2D` `114.7 ms`), `BW_INVERSE_PRISM` is **`4.25x - 5.38x` faster** than `MultiStart_TR` (`491.4 / 487.4 ms`). On FD-Jacobian time-stepping domains (`Nonlinear_Heat_Transfer`, `Stiff_Chemical_Kinetics`, `Nonlinear_RLC_Circuit`), multi-stage homotopy uses `~1.2 - 1.8 s` per solve (slower than `MultiStart_TR`'s `0.5 - 0.9 s` and `Neural_Inverse_MLP`'s `3 ms`, while remaining faster than `LBFGSB` and `Diff_Evolution`).

---

## 4. Zero-Trust `OP-16` Verification Receipt

All `6/6` hostile tests in `test_inverse_op16.py` pass:
1. `6/6` generated domain `.npz` SHA-256 verification + `0` overlap across MLP-train, conformal-calibration, and locked-test parameter draws.
2. Exact analytical adjoint Jacobian parity (`< 1e-6` vs central finite differences on both `Structural_FEM_Beam` and `Porous_Darcy_2D`) plus SDIRK2 stiff kinetics parity (`< 2e-3` vs `scipy.integrate.solve_ivp(method='Radau', rtol=1e-10)`).
3. Exact `0.000000e+00` solver drift under hostile `+1e9` corruption of held-out `theta_test` across `MultiDOF_Vibration`, `Porous_Darcy_2D`, and `Stiff_Chemical_Kinetics`.
4. Scrambled-sensor negative control confirming parameter recovery collapses (`< 0.02` clean -> `> 0.30` scrambled).
5. Independent replay of all `2,880` runs in `inverse_prism_runs.json`, `inverse_prism_replay.npz`, `90%` conformal coverage, and all `7` paired 360-task Wilcoxon p-values.
6. Zero em dashes (`U+2014`) and zero IP firewall leaks across all authored files.
