"""
300-DPI 6-Panel Publication Dashboard for BW-INVERSE-PRISM (Canonical 6-Domain Physical Engineering
Inverse Problems & Noisy Sensor Parameter-Identification Benchmark, 2,880 Verified Solves).

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")


def main() -> None:
    with open(os.path.join(RES_DIR, "inverse_prism_summary.json"), "r", encoding="utf-8") as f:
        s = json.load(f)
    z = np.load(os.path.join(RES_DIR, "inverse_prism_replay.npz"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.30, left=0.055, right=0.965, top=0.895, bottom=0.085)

    fig.suptitle(
        "BW-INVERSE-PRISM: Multi-Scale Homotopy, Adjoint-LM & Laplace-Conformal UQ Across 6 Engineering Inverse Domains",
        fontsize=13.0, fontweight="bold", color="#0F172A", y=0.962,
    )
    fig.text(
        0.5, 0.928,
        "6 Physical Engineering Domains x 3 Sensor Noise Levels {0.1%, 1%, 5%} x 20 Unseen Test Instances = 360 Tasks/Method (2,880 Solves)",
        ha="center", fontsize=9.1, color="#475569",
    )

    doms = s["domains"]
    dom_lbls = ["FEM Beam", "NL Heat", "Stiff Chem", "3DOF Vib", "2D Darcy", "NL RLC"]

    # Panel A: Grouped Bar Chart of Mean Relative Parameter Error across all 6 Domains (log scale)
    ax1 = fig.add_subplot(gs[0, 0])
    m_plot = ["BW_INVERSE_PRISM", "MultiStart_TR", "LBFGSB", "Diff_Evolution", "Neural_Inverse_MLP"]
    m_lbls = ["BW-INVERSE-PRISM", "Multi-Start TRF", "L-BFGS-B", "Diff. Evol.", "Neural MLP"]
    m_cols = ["#059669", "#2563EB", "#D97706", "#7C3AED", "#64748B"]
    x = np.arange(len(doms))
    w = 0.155
    max_val = 0.0
    for idx, (m, lb, col) in enumerate(zip(m_plot, m_lbls, m_cols)):
        vals = [max(s["by_domain"][d][m]["mean_param_err"], 1e-4) for d in doms]
        max_val = max(max_val, max(vals))
        ax1.bar(x + (idx - 2) * w, vals, width=w, label=lb, color=col, alpha=0.92, edgecolor="white", linewidth=0.4)
    ax1.set_yscale("log")
    ax1.set_ylim(2e-3, max_val * 5.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_lbls, fontsize=8.0, rotation=18, ha="right")
    ax1.set_ylabel("Mean Rel. Parameter Error (log)", fontsize=8.5, fontweight="bold")
    ax1.set_title("(A) Unseen Parameter Recovery Across 6 Domains", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax1.legend(fontsize=6.8, ncol=2, loc="upper left", frameon=True, framealpha=0.95)

    # Panel B: Macro-6 Mean vs Median vs P90 Parameter Error across ALL 8 Methods (incl. Ablations!)
    ax2 = fig.add_subplot(gs[0, 1])
    methods_all = list(s["macro_6domain"].keys())
    short_names = {
        "BW_INVERSE_PRISM": "BW-INVERSE-PRISM",
        "Abl_NoHomotopy": "Abl: No Homotopy",
        "Abl_LinearParam": "Abl: Linear Param",
        "MultiStart_TR": "Multi-Start TRF",
        "LBFGSB": "L-BFGS-B",
        "Nelder_Mead": "Nelder-Mead",
        "Diff_Evolution": "Diff. Evolution",
        "Neural_Inverse_MLP": "Neural MLP",
    }
    means = [s["macro_6domain"][m]["macro_mean_param_err"] for m in methods_all]
    meds = [s["macro_6domain"][m]["pooled_median_param_err"] for m in methods_all]
    p90s = [s["macro_6domain"][m]["pooled_p90_param_err"] for m in methods_all]
    y_pos = np.arange(len(methods_all))
    h = 0.26
    ax2.barh(y_pos - h, means, height=h, color="#059669", label="Macro Mean")
    ax2.barh(y_pos, meds, height=h, color="#2563EB", label="Pooled Median")
    ax2.barh(y_pos + h, p90s, height=h, color="#D97706", label="Pooled P90")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([short_names[m] for m in methods_all], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Relative Parameter Error (lower is better)", fontsize=8.5, fontweight="bold")
    ax2.set_title("(B) Macro-6 Mean, Median & P90 Recovery Error", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax2.set_xlim(0, max(p90s) * 1.15)
    ax2.legend(fontsize=7.3, loc="upper right", frameon=True, framealpha=0.95)

    # Panel C: Sensor Noise Scaling Curve (sigma = 0.1%, 1%, 5%)
    ax3 = fig.add_subplot(gs[0, 2])
    sig_keys = ["0.001", "0.01", "0.05"]
    sig_lbls = ["0.1%", "1.0%", "5.0%"]
    sx = np.arange(len(sig_keys))
    for m, lb, col, mk in [
        ("BW_INVERSE_PRISM", "BW-INVERSE-PRISM", "#059669", "o"),
        ("Abl_NoHomotopy", "Abl: No Homotopy", "#14B8A6", "s"),
        ("Abl_LinearParam", "Abl: Linear Param", "#0EA5E9", "P"),
        ("MultiStart_TR", "Multi-Start TRF", "#2563EB", "^"),
        ("LBFGSB", "L-BFGS-B", "#D97706", "D"),
        ("Neural_Inverse_MLP", "Neural MLP", "#64748B", "v"),
    ]:
        ys = [s["macro_6domain"][m]["by_noise_macro_err"][k] for k in sig_keys]
        ax3.plot(sx, ys, marker=mk, linewidth=2.2 if m == "BW_INVERSE_PRISM" else 1.4, label=lb, color=col)
    ax3.set_yscale("log")
    ax3.set_xticks(sx)
    ax3.set_xticklabels(sig_lbls, fontsize=8.5)
    ax3.set_xlabel("Observation Sensor Noise Level (sigma)", fontsize=8.5, fontweight="bold")
    ax3.set_ylabel("Macro 6-Domain Rel. Error (log)", fontsize=8.5, fontweight="bold")
    ax3.set_title("(C) Robustness Across Sensor Noise Regimes", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax3.legend(fontsize=6.8, ncol=2, loc="lower right", frameon=True, framealpha=0.95)

    # Panel D: 90% Parameter Uncertainty Interval Calibration (Laplace-Conformal vs Raw Laplace)
    ax4 = fig.add_subplot(gs[1, 0])
    conf_cov = [100.0 * s["uq_90_summary"]["by_domain"][d]["conformal_90_coverage"] for d in doms]
    raw_cov = [100.0 * s["uq_90_summary"]["by_domain"][d]["raw_laplace_90_coverage"] for d in doms]
    ax4.bar(x - 0.18, conf_cov, width=0.34, color="#059669", label="Laplace-Conformal (Blind)")
    ax4.bar(x + 0.18, raw_cov, width=0.34, color="#94A3B8", label="Raw Laplace (Uncal.)")
    ax4.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.6, label="90% Target")
    ax4.set_ylim(45, 108)
    ax4.set_xticks(x)
    ax4.set_xticklabels(dom_lbls, fontsize=8.0, rotation=18, ha="right")
    ax4.set_ylabel("Empirical Parameter Coverage (%)", fontsize=8.5, fontweight="bold")
    ax4.set_title("(D) 90% Uncertainty Interval Calibration", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax4.legend(fontsize=7.0, loc="lower right", frameon=True, framealpha=0.95)

    # Panel E: Structural FEM 10-Bay Stiffness & Damage Localization (True vs Estimated + 90% Conformal CI)
    ax5 = fig.add_subplot(gs[1, 1])
    th_t = z["Structural_FEM_Beam__theta_true0"]
    th_h = z["Structural_FEM_Beam__theta_hat0"]
    slap = z["Structural_FEM_Beam__sigma_lap0"]
    q90 = float(z["Structural_FEM_Beam__q90_blind"][0])
    bays = np.arange(1, len(th_t) + 1)
    ax5.errorbar(bays, th_h, yerr=q90 * slap, fmt="o", color="#059669", ecolor="#10B981", elinewidth=2.0, capsize=3.5, label="BW-INVERSE-PRISM +/- 90% CI")
    ax5.plot(bays, th_t, "s--", color="#0F172A", linewidth=1.4, markersize=5.0, label="True Bay Stiffness EI")
    ax5.set_xticks(bays)
    ax5.set_xlabel("Cantilever Beam Bay Index", fontsize=8.5, fontweight="bold")
    ax5.set_ylabel("Bending Stiffness EI", fontsize=8.5, fontweight="bold")
    ax5.set_title("(E) FEM Beam Damage Localization (1% Noise)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax5.legend(fontsize=7.2, loc="lower left", frameon=True, framealpha=0.95)

    # Panel F: 3-DOF Vibration Impulse Response Fit (Noisy Sensor vs Recovered Waveform, 1% Noise)
    ax6 = fig.add_subplot(gs[1, 2])
    yo = z["MultiDOF_Vibration__y_obs0"].reshape(3, 56)
    yp = z["MultiDOF_Vibration__y_pred0"].reshape(3, 56)
    t_ax = np.arange(1, 57) * 0.14
    ax6.scatter(t_ax, yo[0], s=14, color="#64748B", alpha=0.75, label="Noisy Sensor (DOF 1)")
    ax6.plot(t_ax, yp[0], color="#059669", linewidth=2.0, label="BW-INVERSE-PRISM (DOF 1)")
    ax6.scatter(t_ax, yo[2] - 1.5, s=14, color="#94A3B8", alpha=0.75, label="Noisy Sensor (DOF 3, -1.5)")
    ax6.plot(t_ax, yp[2] - 1.5, color="#2563EB", linewidth=1.8, linestyle="--", label="BW-INVERSE-PRISM (DOF 3)")
    ax6.set_xlabel("Time t (s)", fontsize=8.5, fontweight="bold")
    ax6.set_ylabel("Displacement (offset)", fontsize=8.5, fontweight="bold")
    ax6.set_title("(F) 3-DOF Vibrational Waveform Inversion (1% Noise)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax6.legend(fontsize=6.8, loc="upper right", frameon=True, framealpha=0.95)

    out_path = os.path.join(RES_DIR, "bw_inverse_prism_dashboard.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {out_path} ({os.path.getsize(out_path):,} B)")


if __name__ == "__main__":
    main()
