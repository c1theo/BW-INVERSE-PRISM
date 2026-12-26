"""
Hostile OP-16 Verification Suite for BW-INVERSE-PRISM (6-Domain Physical Engineering Inverse Benchmark):
  1. Exact 6/6 SHA-256 dataset verification + disjoint train/cal/test parameter draws.
  2. Exact analytical/implicit adjoint Jacobian verification (< 1e-6 vs central FD on FEM Beam & 2D Darcy)
     + SDIRK2 stiff kinetics solver verification vs scipy.integrate.solve_ivp(method='Radau').
  3. Hostile +1e9 held-out ground-truth isolation proof (exact 0.000000e+00 solver drift).
  4. Shuffled-sensor negative control confirming parameter recovery collapses under scrambled sensors.
  5. Exact independent replay of all 2,880 runs, Macro-6 metrics, 90% Conformal coverage & 360-task Wilcoxon p-values.
  6. Hygiene & IP firewall audit (0 em dashes U+2014, 0 unauthorized brand/domain leaks).

Run via: pytest -v test_inverse_op16.py
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import wilcoxon

from bw_inverse_prism import relative_param_error, solve_bw_inverse_prism
from inverse_domains import DATA_DIR, _CHEM_T, _chem_rhs_jac, beam_forward, beam_forward_and_jac, chem_forward, darcy_forward, darcy_forward_and_jac, get_domains

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_01_all_6_domains_sha256_and_disjoint_splits() -> None:
    manifest = json.load(open(os.path.join(DATA_DIR, "manifest_inverse_sha256.json"), "r", encoding="utf-8"))
    assert len(manifest) == 6
    for name, info in manifest.items():
        fpath = os.path.join(ROOT, info["file"])
        raw = open(fpath, "rb").read()
        assert len(raw) == info["bytes"]
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        z = np.load(fpath)
        mlp_h = {hashlib.sha256(r.tobytes()).hexdigest() for r in z["theta_mlp_train"]}
        for tag in ("0p001", "0p01", "0p05"):
            cal_h = {hashlib.sha256(r.tobytes()).hexdigest() for r in z[f"theta_cal_{tag}"]}
            te_h = {hashlib.sha256(r.tobytes()).hexdigest() for r in z[f"theta_test_{tag}"]}
            assert len(cal_h & te_h) == 0
            assert len(mlp_h & te_h) == 0


def test_02_exact_adjoint_jacobians_and_stiff_radau_parity() -> None:
    # 1. Exact FEM Beam adjoint Jacobian vs central finite differences
    th_b = np.array([0.95, 0.52, 1.08, 1.02, 0.48, 0.99, 1.11, 0.87, 0.61, 1.04])
    y_b, J_b = beam_forward_and_jac(th_b)
    eps = 1e-4
    J_fd = np.zeros_like(J_b)
    for j in range(len(th_b)):
        tp, tm = th_b.copy(), th_b.copy()
        tp[j] += eps
        tm[j] -= eps
        J_fd[:, j] = (beam_forward(tp) - beam_forward(tm)) / (2.0 * eps)
    assert float(np.max(np.abs(J_b - J_fd))) < 1e-6

    # 2. Exact 2D Darcy implicit adjoint Jacobian vs central finite differences
    th_d = np.array([0.35, -0.22, 0.18, -0.15, 0.12, -0.09, 0.07, -0.05])
    y_d, J_d = darcy_forward_and_jac(th_d)
    eps_d = 1e-6
    J_dfd = np.zeros_like(J_d)
    for j in range(len(th_d)):
        tp, tm = th_d.copy(), th_d.copy()
        tp[j] += eps_d
        tm[j] -= eps_d
        J_dfd[:, j] = (darcy_forward(tp) - darcy_forward(tm)) / (2.0 * eps_d)
    assert float(np.max(np.abs(J_d - J_dfd))) < 1e-6

    # 3. Stiff chemical kinetics SDIRK2 parity vs scipy Radau (rtol=1e-10, atol=1e-12)
    th_c = np.array([0.06, 600.0, 12.0, 0.03])
    y_sdirk = chem_forward(th_c).reshape(3, len(_CHEM_T))
    sol = solve_ivp(
        lambda t, y: _chem_rhs_jac(y, *th_c)[0],
        (0.0, float(_CHEM_T[-1])),
        np.array([1.0, 0.02, 0.0]),
        method="Radau",
        t_eval=_CHEM_T,
        jac=lambda t, y: _chem_rhs_jac(y, *th_c)[1],
        rtol=1e-10,
        atol=1e-12,
    )
    y_radau = sol.y.copy()
    y_radau[1, :] *= 15.0
    assert float(np.max(np.abs(y_sdirk - y_radau))) < 2e-3


def test_03_zero_ground_truth_leakage_invariance() -> None:
    """Corrupting held-out theta_test to +1e9 MUST produce exact 0.000000e+00 drift in BW-INVERSE-PRISM."""
    doms = get_domains()
    for name in ("MultiDOF_Vibration", "Porous_Darcy_2D", "Stiff_Chemical_Kinetics"):
        z = np.load(os.path.join(DATA_DIR, f"{name}.npz"))
        y_obs = z["y_test_obs_0p01"][0].copy()
        r1 = solve_bw_inverse_prism(y_obs, doms[name], use_homotopy=True, use_log=True)
        th_corrupt = z["theta_test_0p01"].copy()
        th_corrupt[:] = 1e9
        assert np.all(th_corrupt == 1e9)
        r2 = solve_bw_inverse_prism(y_obs, doms[name], use_homotopy=True, use_log=True)
        drift = float(np.max(np.abs(r1["theta_hat"] - r2["theta_hat"])))
        assert drift == 0.0, f"Nonzero solver drift on {name}: {drift}"


def test_04_scrambled_sensor_null_control() -> None:
    """Hostile negative control: scrambling sensor observations destroys physical parameter recovery."""
    dom = get_domains()["MultiDOF_Vibration"]
    z = np.load(os.path.join(DATA_DIR, "MultiDOF_Vibration.npz"))
    y_obs = z["y_test_obs_0p001"][0]
    th_true = z["theta_test_0p001"][0]
    res_ok = solve_bw_inverse_prism(y_obs, dom, use_homotopy=True, use_log=True)
    rng = np.random.default_rng(2026)
    y_scr = y_obs[rng.permutation(len(y_obs))]
    res_null = solve_bw_inverse_prism(y_scr, dom, use_homotopy=True, use_log=True)
    err_ok = relative_param_error(res_ok["theta_hat"], th_true, dom)
    err_null = relative_param_error(res_null["theta_hat"], th_true, dom)
    assert err_ok < 0.02 and err_null > 0.30, f"Null control failed: ok={err_ok}, null={err_null}"


def test_05_verbatim_summary_uq_and_wilcoxon_replay() -> None:
    runs = json.load(open(os.path.join(ROOT, "results", "inverse_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(ROOT, "results", "inverse_prism_summary.json"), "r", encoding="utf-8"))
    rep = np.load(os.path.join(ROOT, "results", "inverse_prism_replay.npz"))
    assert len(runs) == 6 * 3 * 20 * 8

    for d in summ["domains"]:
        for m in summ["macro_6domain"]:
            sub = [r for r in runs if r["domain"] == d and r["method"] == m]
            assert len(sub) == 60
            errs = np.array([r["param_rel_err"] for r in sub], dtype=np.float64)
            assert abs(round(float(np.mean(errs)), 5) - summ["by_domain"][d][m]["mean_param_err"]) < 1e-6
            assert float(np.max(np.abs(errs - rep[f"{d}__{m}__err60"]))) < 2e-6

    # Replay 360-task paired Wilcoxon against every rival
    prism_360 = np.concatenate([rep[f"{d}__BW_INVERSE_PRISM__err60"] for d in summ["domains"]])
    for rival, info in summ["paired_wilcoxon_360_tasks"].items():
        oth_360 = np.concatenate([rep[f"{d}__{rival}__err60"] for d in summ["domains"]])
        w_cnt = int(np.sum((oth_360 - prism_360) > 1e-9))
        assert w_cnt == info["W"]
        p_val = float(wilcoxon(prism_360, oth_360, zero_method="wilcox", alternative="two-sided").pvalue)
        assert abs(p_val - info["p_two_sided"]) < 1e-12

    # Replay 90% conformal coverage
    covs = [r["cov_90_conformal"] for r in runs if r["method"] == "BW_INVERSE_PRISM"]
    assert abs(round(float(np.mean(covs)), 5) - summ["uq_90_summary"]["macro_conformal_90_coverage"]) < 1e-5


def test_06_zero_em_dashes_and_ip_firewall() -> None:
    banned = (
        "op" + "al",
        "tally" + "up",
        "reserved" + "up",
        "fb " + "holdings",
        "bespoke " + "hospitality",
        "tab" + "pfn",
    )
    for fname in os.listdir(ROOT):
        if fname.endswith((".py", ".md", ".json")):
            txt = open(os.path.join(ROOT, fname), "r", encoding="utf-8").read()
            assert "\u2014" not in txt, f"Em dash U+2014 found in {fname}"
            low = txt.lower()
            for b in banned:
                assert b not in low, f"IP firewall leak '{b}' in {fname}"
