# BW-INVERSE-PRISM: Multi-Scale Frequency-Time Homotopy, Exact Adjoint Levenberg-Marquardt & Blind Laplace-Conformal UQ Across 6 Physical Engineering Inverse Domains

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Author](https://img.shields.io/badge/Author-BespokeWorks%20AI%20Ltd-059669.svg)](https://bespokeworks.ai)

**Author:** Theo Coleman (BespokeWorks AI Ltd, [https://bespokeworks.ai](https://bespokeworks.ai), Birmingham, UK)  
**Preprint:** [BW_INVERSE_PRISM_PREPRINT.pdf](BW_INVERSE_PRISM_PREPRINT.pdf) (CC-BY-4.0)  
**Full Report:** [INVERSE_PRISM_REPORT.md](INVERSE_PRISM_REPORT.md)

![BW-INVERSE-PRISM 6-Panel Dashboard](results/bw_inverse_prism_dashboard.png)

## Key Verified Results (`6` Engineering Domains x `3` Noise Levels x `20` Unseen Instances = `360` Tasks/Method, `2,880` Solves)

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

**Blind Laplace-Conformal `90%` Parameter Coverage:** **`90.17%`** Macro 6-Domain coverage (`+0.17 pp` from nominal, zero noise-level oracle).

## Reproduce & Verify

```bash
pip install numpy scipy torch matplotlib pytest
python inverse_domains.py        # Generates SHA-256 pinned 6-domain datasets
python run_inverse_prism.py      # Reproduces all 2,880 inverse solves across 6 CPU cores
python make_inverse_dashboard.py # Rebuilds 300-DPI 6-panel dashboard
pytest -v test_inverse_op16.py   # Runs 6/6 adjoint, leakage, null & replay tests
```
