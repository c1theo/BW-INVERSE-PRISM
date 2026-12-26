"""
Full 6-Domain Physical Engineering Inverse Problems & Noisy Sensor Parameter-Identification Runner.
Evaluates ALL 6 engineering domains x 3 sensor noise levels {0.001, 0.01, 0.05} x 20 unseen instances
= 360 inverse tasks per method x 8 methods = 2,880 verified inverse solves + strictly disjoint
held-out Split-Conformal Laplace 90% Parameter Uncertainty Interval calibration & evaluation.
Executes all 6 independent domains concurrently across 6 CPU processes with 100% deterministic ordering.

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

from bw_inverse_prism import (
    predict_neural_inverse_mlp,
    relative_param_error,
    solve_bw_inverse_prism,
    solve_diff_evolution,
    solve_lbfgsb,
    solve_multistart_tr,
    solve_nelder_mead,
    train_neural_inverse_mlp,
)
from inverse_domains import DATA_DIR, NOISE_LEVELS, N_CAL_PER_NOISE, N_TEST_PER_NOISE, generate_all_6_domains, get_domains

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")

METHODS = [
    "BW_INVERSE_PRISM",
    "Abl_NoHomotopy",
    "Abl_LinearParam",
    "MultiStart_TR",
    "LBFGSB",
    "Nelder_Mead",
    "Diff_Evolution",
    "Neural_Inverse_MLP",
]


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    diff = b - a  # positive means a < b (lower error is better)
    wins = int(np.sum(diff > 1e-9))
    losses = int(np.sum(diff < -1e-9))
    ties = int(len(diff) - wins - losses)
    if wins + losses == 0:
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return {"W": wins, "T": ties, "L": losses, "mean_delta": round(float(np.mean(a - b)), 6), "p_two_sided": p}


def _run_one_domain(d_name: str) -> Tuple[str, List[Dict[str, Any]], Dict[str, np.ndarray], Dict[str, Any]]:
    import torch
    torch.set_num_threads(1)

    dom = get_domains()[d_name]
    z = np.load(os.path.join(DATA_DIR, f"{d_name}.npz"))
    mlp_bundle = train_neural_inverse_mlp(z["y_mlp_clean"], z["theta_mlp_train"], dom, seed=42)

    # Strictly Calibration-Only Laplace-Conformal 90% quantile q_90 (ZERO test peeking!)
    cal_all_scores: List[np.ndarray] = []
    for sig in NOISE_LEVELS:
        tag = str(sig).replace(".", "p")
        th_cal = z[f"theta_cal_{tag}"]
        yn_cal = z[f"y_cal_obs_{tag}"]
        sc_list = []
        for i in range(N_CAL_PER_NOISE):
            res_c = solve_bw_inverse_prism(yn_cal[i], dom, use_homotopy=True, use_log=True)
            sc = np.abs(th_cal[i] - res_c["theta_hat"]) / res_c["sigma_lap"]
            sc_list.append(sc)
        cal_all_scores.append(np.concatenate(sc_list))

    pooled_sc = np.concatenate(cal_all_scores)
    n_cp = len(pooled_sc)
    q_90_blind = float(np.quantile(pooled_sc, min(1.0, float(np.ceil((n_cp + 1) * 0.90)) / float(n_cp)), method="higher"))

    dom_rows: List[Dict[str, Any]] = []
    dom_replay: Dict[str, np.ndarray] = {}
    cov_conformal_hits: List[float] = []
    cov_raw_laplace_hits: List[float] = []
    rel_width_conf: List[float] = []
    err_by_method: Dict[str, List[float]] = {m: [] for m in METHODS}

    for sig in NOISE_LEVELS:
        tag = str(sig).replace(".", "p")
        th_te = z[f"theta_test_{tag}"]
        yn_te = z[f"y_test_obs_{tag}"]

        for i in range(N_TEST_PER_NOISE):
            y_obs = yn_te[i]
            th_true = th_te[i]

            for m in METHODS:
                if m == "BW_INVERSE_PRISM":
                    res = solve_bw_inverse_prism(y_obs, dom, use_homotopy=True, use_log=True)
                elif m == "Abl_NoHomotopy":
                    res = solve_bw_inverse_prism(y_obs, dom, use_homotopy=False, use_log=True)
                elif m == "Abl_LinearParam":
                    res = solve_bw_inverse_prism(y_obs, dom, use_homotopy=True, use_log=False)
                elif m == "MultiStart_TR":
                    res = solve_multistart_tr(y_obs, dom)
                elif m == "LBFGSB":
                    res = solve_lbfgsb(y_obs, dom)
                elif m == "Nelder_Mead":
                    res = solve_nelder_mead(y_obs, dom)
                elif m == "Diff_Evolution":
                    res = solve_diff_evolution(y_obs, dom, seed=1000 + i)
                elif m == "Neural_Inverse_MLP":
                    res = predict_neural_inverse_mlp(mlp_bundle, y_obs, dom)
                else:
                    raise ValueError(m)

                p_err = relative_param_error(res["theta_hat"], th_true, dom)
                err_by_method[m].append(p_err)

                row: Dict[str, Any] = {
                    "domain": d_name,
                    "sigma": sig,
                    "instance": i,
                    "method": m,
                    "param_rel_err": round(p_err, 6),
                    "fit_rmse": round(float(res["fit_rmse"]), 6),
                    "wall_sec": round(float(res["wall_sec"]), 5),
                }

                if m == "BW_INVERSE_PRISM":
                    slap = res["sigma_lap"]
                    th_h = res["theta_hat"]
                    in_conf = np.abs(th_true - th_h) <= (q_90_blind * slap)
                    in_raw = np.abs(th_true - th_h) <= (1.6448536 * slap)
                    cov_c = float(np.mean(in_conf))
                    cov_r = float(np.mean(in_raw))
                    span = dom.bounds_hi - dom.bounds_lo
                    rw = float(np.mean(2.0 * q_90_blind * slap / span))
                    cov_conformal_hits.append(cov_c)
                    cov_raw_laplace_hits.append(cov_r)
                    rel_width_conf.append(rw)
                    row["cov_90_conformal"] = round(cov_c, 6)
                    row["cov_90_raw_laplace"] = round(cov_r, 6)
                    row["rel_width_90"] = round(rw, 6)

                    if sig == 0.01 and i == 0:
                        dom_replay[f"{d_name}__theta_true0"] = th_true
                        dom_replay[f"{d_name}__theta_hat0"] = th_h
                        dom_replay[f"{d_name}__sigma_lap0"] = slap
                        dom_replay[f"{d_name}__q90_blind"] = np.array([q_90_blind])
                        dom_replay[f"{d_name}__y_obs0"] = y_obs
                        dom_replay[f"{d_name}__y_pred0"] = dom.forward_fn(th_h)

                dom_rows.append(row)

    for m in METHODS:
        dom_replay[f"{d_name}__{m}__err60"] = np.array(err_by_method[m], dtype=np.float64)

    dom_uq = {
        "q90_blind": round(q_90_blind, 5),
        "conformal_90_coverage": round(float(np.mean(cov_conformal_hits)), 5),
        "raw_laplace_90_coverage": round(float(np.mean(cov_raw_laplace_hits)), 5),
        "mean_rel_width_90": round(float(np.mean(rel_width_conf)), 5),
    }
    return d_name, dom_rows, dom_replay, dom_uq


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    t_all = time.perf_counter()
    generate_all_6_domains()
    domains = get_domains()
    dom_names = list(domains.keys())

    print(f"\nRunning BW-INVERSE-PRISM 6-Domain Benchmark across 6 parallel CPU workers (360 tasks x 8 methods = 2,880 solves)...", flush=True)

    results_map: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], Dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_run_one_domain, dn): dn for dn in dom_names}
        for fut in concurrent.futures.as_completed(futs):
            dn, d_rows, d_rep, d_uq = fut.result()
            results_map[dn] = (d_rows, d_rep, d_uq)
            p_err = float(np.mean(d_rep[f"{dn}__BW_INVERSE_PRISM__err60"]))
            tr_err = float(np.mean(d_rep[f"{dn}__MultiStart_TR__err60"]))
            print(
                f"  [DONE] {dn:<24} | BW_INVERSE_PRISM={p_err:.4f} vs MultiStart_TR={tr_err:.4f} | "
                f"90% ConfCov={d_uq['conformal_90_coverage']*100:.1f}%",
                flush=True,
            )

    all_rows: List[Dict[str, Any]] = []
    replay_store: Dict[str, np.ndarray] = {}
    uq_summary: Dict[str, Any] = {}
    for dn in dom_names:
        d_rows, d_rep, d_uq = results_map[dn]
        all_rows.extend(d_rows)
        replay_store.update(d_rep)
        uq_summary[dn] = d_uq

    np.savez_compressed(os.path.join(RES_DIR, "inverse_prism_replay.npz"), **replay_store)

    by_domain: Dict[str, Dict[str, Any]] = {}
    for d_name in dom_names:
        by_domain[d_name] = {}
        print(f"\n--- Domain: {d_name} (blind conformal q_90={uq_summary[d_name]['q90_blind']:.3f}, Cov={uq_summary[d_name]['conformal_90_coverage']*100:.2f}%) ---", flush=True)
        for m in METHODS:
            sub = [r for r in all_rows if r["domain"] == d_name and r["method"] == m]
            errs = np.array([r["param_rel_err"] for r in sub], dtype=np.float64)
            by_domain[d_name][m] = {
                "mean_param_err": round(float(np.mean(errs)), 5),
                "median_param_err": round(float(np.median(errs)), 5),
                "p90_param_err": round(float(np.quantile(errs, 0.90)), 5),
                "mean_fit_rmse": round(float(np.mean([r["fit_rmse"] for r in sub])), 5),
                "mean_wall_ms": round(1000.0 * float(np.mean([r["wall_sec"] for r in sub])), 2),
                "by_noise_mean_err": {
                    str(sig): round(float(np.mean([r["param_rel_err"] for r in sub if r["sigma"] == sig])), 5)
                    for sig in NOISE_LEVELS
                },
            }
            s_dm = by_domain[d_name][m]
            print(f"  {m:<20} | Mean={s_dm['mean_param_err']:.4f} | Med={s_dm['median_param_err']:.4f} | RMSE={s_dm['mean_fit_rmse']:.4f} | {s_dm['mean_wall_ms']:6.1f} ms", flush=True)

    macro_6: Dict[str, Any] = {}
    for m in METHODS:
        sub_all = [r for r in all_rows if r["method"] == m]
        errs_all = np.array([r["param_rel_err"] for r in sub_all], dtype=np.float64)
        macro_6[m] = {
            "macro_mean_param_err": round(float(np.mean([by_domain[d][m]["mean_param_err"] for d in dom_names])), 5),
            "pooled_median_param_err": round(float(np.median(errs_all)), 5),
            "pooled_p90_param_err": round(float(np.quantile(errs_all, 0.90)), 5),
            "macro_fit_rmse": round(float(np.mean([by_domain[d][m]["mean_fit_rmse"] for d in dom_names])), 5),
            "mean_wall_ms": round(1000.0 * float(np.mean([r["wall_sec"] for r in sub_all])), 2),
            "by_noise_macro_err": {
                str(sig): round(float(np.mean([by_domain[d][m]["by_noise_mean_err"][str(sig)] for d in dom_names])), 5)
                for sig in NOISE_LEVELS
            },
        }

    prism_360 = np.concatenate([replay_store[f"{d}__BW_INVERSE_PRISM__err60"] for d in dom_names])
    wilcoxon_360: Dict[str, Any] = {}
    wilcoxon_by_domain: Dict[str, Dict[str, Any]] = {d: {} for d in dom_names}
    for oth in METHODS[1:]:
        oth_360 = np.concatenate([replay_store[f"{d}__{oth}__err60"] for d in dom_names])
        wilcoxon_360[oth] = _paired_wilcoxon(prism_360, oth_360)
        for d in dom_names:
            wilcoxon_by_domain[d][oth] = _paired_wilcoxon(
                replay_store[f"{d}__BW_INVERSE_PRISM__err60"],
                replay_store[f"{d}__{oth}__err60"],
            )

    uq_pooled = {
        "macro_conformal_90_coverage": round(float(np.mean([v["conformal_90_coverage"] for v in uq_summary.values()])), 5),
        "macro_raw_laplace_90_coverage": round(float(np.mean([v["raw_laplace_90_coverage"] for v in uq_summary.values()])), 5),
        "macro_rel_width_90": round(float(np.mean([v["mean_rel_width_90"] for v in uq_summary.values()])), 5),
        "by_domain": uq_summary,
    }

    summary = {
        "engine": "BW-INVERSE-PRISM (Canonical 6-Domain Physical Engineering Inverse Problems Benchmark)",
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "domains": dom_names,
        "noise_levels": NOISE_LEVELS,
        "n_test_tasks_per_method": len(dom_names) * len(NOISE_LEVELS) * N_TEST_PER_NOISE,
        "n_total_solves": len(all_rows),
        "macro_6domain": macro_6,
        "uq_90_summary": uq_pooled,
        "by_domain": by_domain,
        "paired_wilcoxon_360_tasks": wilcoxon_360,
        "paired_wilcoxon_by_domain_60_tasks": wilcoxon_by_domain,
    }

    with open(os.path.join(RES_DIR, "inverse_prism_runs.json"), "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    with open(os.path.join(RES_DIR, "inverse_prism_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BW-INVERSE-PRISM 6-DOMAIN MACRO SUMMARY (360 TASKS) ================", flush=True)
    for m in METHODS:
        s = macro_6[m]
        print(
            f"  {m:<20} | MacroErr={s['macro_mean_param_err']:.5f} | Med={s['pooled_median_param_err']:.5f} "
            f"| P90={s['pooled_p90_param_err']:.5f} | RMSE={s['macro_fit_rmse']:.5f} | {s['mean_wall_ms']:6.1f} ms",
            flush=True,
        )
    print(
        f"\n  Laplace-Conformal 90% Coverage: {uq_pooled['macro_conformal_90_coverage']*100:.2f}% "
        f"(vs Raw Laplace {uq_pooled['macro_raw_laplace_90_coverage']*100:.2f}%)",
        flush=True,
    )
    print(f"Total wall time: {summary['total_wall_sec']}s. Saved -> results/inverse_prism_summary.json", flush=True)


if __name__ == "__main__":
    main()
