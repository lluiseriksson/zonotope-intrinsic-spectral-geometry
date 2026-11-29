"""Run deterministic Track AA (ARR-2026-07YK8GG6HH8RKRPT) benchmark suite,
print Table 1 exact summary metrics, and generate vector PDF Figures 1 and 2."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from zonotope_geometry import (
    ellipsoid_sandwich_analysis,
    intrinsic_volume_exact,
    leverage_sharpened_floor_analysis,
    marginal_addition_analysis,
    mixed_volume_spectral_analysis,
    renyi_entropy_analysis,
)
from test_zonotope_geometry import _make_benchmark_frames, _regular_polygon_frame


def main() -> None:
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    frames = _make_benchmark_frames(seed=20261129)
    rng = np.random.default_rng(20261129)

    # 1. Theorem 2.1 summary
    n_t2 = 0
    max_cb_err = 0.0
    max_renyi_err = 0.0
    min_h1_ratio = float("inf")
    max_nk_ratio = 0.0
    for name, V in frames:
        r = int(np.linalg.matrix_rank(V))
        for k in range(1, r + 1):
            res = renyi_entropy_analysis(V, k)
            n_t2 += 1
            max_cb_err = max(max_cb_err, abs(res["sum_dets"] - res["ek"]) / max(1.0, res["ek"]))
            max_renyi_err = max(max_renyi_err, abs(res["Vk"] - res["exact_renyi"]) / max(1.0, res["Vk"]))
            min_h1_ratio = min(min_h1_ratio, res["Vk"] / res["lb_H1"])
            max_nk_ratio = max(max_nk_ratio, res["Vk"] / res["ub_Nk"])

    # 2. Theorem 3.1 summary
    n_t3 = 0
    max_tau_sum_err = 0.0
    min_rin_ratio = float("inf")
    max_rout_ratio = 0.0
    max_aspect_slack = 0.0
    for name, V in frames:
        d = V.shape[0]
        if np.linalg.matrix_rank(V) < d:
            continue
        res = ellipsoid_sandwich_analysis(V, rng=rng)
        n_t3 += 1
        max_tau_sum_err = max(max_tau_sum_err, abs(res["tau_sum"] - d))
        min_rin_ratio = min(min_rin_ratio, res["r_in"] / res["lb_rin"])
        max_rout_ratio = max(max_rout_ratio, res["R_out"] / res["ub_Rout"])
        max_aspect_slack = max(max_aspect_slack, res["aspect_ratio"] / res["aspect_ratio_bound"])

    # 3. Theorem 4.1 summary
    n_t4 = 0
    max_marg_err = 0.0
    max_euler_err = 0.0
    min_lev_ratio = float("inf")
    max_gain_factor = 0.0
    for name, V in frames[:60]:
        d, m = V.shape
        v_new = rng.normal(size=d)
        for k in range(1, d + 1):
            n_t4 += 1
            mr = marginal_addition_analysis(V, v_new, k)
            max_marg_err = max(max_marg_err, abs(mr["sq_sum"] - mr["ek_diff"]) / max(1.0, mr["ek_diff"]))
            lr = leverage_sharpened_floor_analysis(V, k)
            max_euler_err = max(max_euler_err, abs(lr["euler_sum"] - lr["k_Vk"]) / max(1.0, lr["k_Vk"]))
            min_lev_ratio = min(min_lev_ratio, lr["Vk"] / lr["lb_sharpened"])
            max_gain_factor = max(max_gain_factor, lr["gain_factor"])

    # 4. Theorem 5.1 summary
    n_t5 = 40
    max_ck_err = 0.0
    min_mixed_ratio = float("inf")
    min_newton = float("inf")
    min_dom_ratio = float("inf")
    rng5 = np.random.default_rng(20261130)
    for idx in range(n_t5):
        d = 2 if idx < 15 else (3 if idx < 32 else 4)
        m1 = d + (idx % 4)
        m2 = d + ((idx + 1) % 4)
        V1 = rng5.normal(size=(d, m1))
        V2 = rng5.normal(size=(d, m2))
        t = 0.7 if idx % 2 == 0 else 1.5
        res = mixed_volume_spectral_analysis(V1, V2, t=t)
        for k in range(d + 1):
            max_ck_err = max(max_ck_err, abs(res["sq_k"][k] - res["c_k"][k]) / max(1.0, res["c_k"][k]))
            if res["lb_k"][k] > 1e-12:
                min_mixed_ratio = min(min_mixed_ratio, res["M_k"][k] / res["lb_k"][k])
        for nm in res["newton_margins"]:
            min_newton = min(min_newton, nm)
        min_dom_ratio = min(min_dom_ratio, res["vol_sum_lb"] / res["vol_sum_gram"])

    summary = {
        "n_frames": len(frames),
        "n_t2": n_t2,
        "max_cb_err": max_cb_err,
        "max_renyi_err": max_renyi_err,
        "min_h1_ratio": min_h1_ratio,
        "max_nk_ratio": max_nk_ratio,
        "n_t3": n_t3,
        "max_tau_sum_err": max_tau_sum_err,
        "min_rin_ratio": min_rin_ratio,
        "max_rout_ratio": max_rout_ratio,
        "max_aspect_slack": max_aspect_slack,
        "n_t4": n_t4,
        "max_marg_err": max_marg_err,
        "max_euler_err": max_euler_err,
        "min_lev_ratio": min_lev_ratio,
        "max_gain_factor": max_gain_factor,
        "n_t5": n_t5,
        "max_ck_err": max_ck_err,
        "min_mixed_ratio": min_mixed_ratio,
        "min_newton": min_newton,
        "min_dom_ratio": min_dom_ratio,
    }
    print(json.dumps(summary, indent=2))
    (ROOT / "paper" / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # =========================================================================
    # FIGURE 1: (a) Theorem 2.1 Renyi-Entropy Intrinsic Volume Sandwich across
    # m = 3..12 for d=3 random tight frames; (b) Theorem 3.1 Ellipsoid Inclusion
    # Radii r_in, avg_phi, R_out vs leverage bounds for regular 2m-gons (d=2).
    # =========================================================================
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Panel (a): d=3 isotropic random frames, k=3 (normalized by 2^3 sqrt(det G))
    ms_3 = list(range(3, 12))
    rng_f1 = np.random.default_rng(42)
    rat_pmax, rat_H1, rat_exact, rat_Nk, rat_lev = [], [], [], [], []
    for m in ms_3:
        A = rng_f1.normal(size=(3, m))
        G = A @ A.T
        ev, ec = np.linalg.eigh(G)
        V = ((ec / np.sqrt(ev)) @ ec.T) @ A
        r2 = renyi_entropy_analysis(V, 3)
        r4 = leverage_sharpened_floor_analysis(V, 3)
        scale = r2["lb_gram"]
        rat_pmax.append(r2["lb_pmax"] / scale)
        rat_H1.append(r2["lb_H1"] / scale)
        rat_exact.append(r2["Vk"] / scale)
        rat_Nk.append(r2["ub_Nk"] / scale)
        rat_lev.append(r4["lb_sharpened"] / scale)

    ax1.semilogy(ms_3, rat_Nk, "s--", color="#b2182b", lw=1.6, ms=4.5, label=r"Upper: $\sqrt{N_3(V)}$")
    ax1.semilogy(ms_3, rat_exact, "o-", color="#1b7837", lw=2.0, ms=5.0, label=r"Exact: $e^{H_{1/2}(p^{(3)})/2}$")
    ax1.semilogy(ms_3, rat_H1, "^-", color="#2166ac", lw=1.6, ms=4.5, label=r"Lower (Shannon): $e^{H_1(p^{(3)})/2}$")
    ax1.semilogy(ms_3, rat_pmax, "d:", color="#762a83", lw=1.4, ms=4.2, label=r"Lower (Max-basis): $(p_{\max}^{(3)})^{-1/2}$")
    ax1.semilogy(ms_3, rat_lev, "v-.", color="#e08214", lw=1.5, ms=4.5, label=r"Leverage floor: $\frac{1}{3}\sum\sqrt{\tau_j}$")
    ax1.set_title(r"(a) Theorem 2.1 & 4.1(b) Sandwich ($d=k=3$)")
    ax1.set_xlabel(r"Number of generators $m$")
    ax1.set_ylabel(r"Normalized volume $\mathrm{Vol}_3(Z(V)) / (8\sqrt{\det G})$")
    ax1.grid(True, which="both", alpha=0.25, ls="--")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Regular 2m-gons in R^2 (tau_j = 2/m, so lb_rin = sqrt(m/2), ub_Rout = sqrt(m))
    ms_2 = list(range(2, 13))
    lb_r, r_ins, avgs, r_outs, ub_R = [], [], [], [], []
    for m in ms_2:
        V2 = _regular_polygon_frame(m)
        r3 = ellipsoid_sandwich_analysis(V2)
        lb_r.append(r3["lb_rin"])
        r_ins.append(r3["r_in"])
        avgs.append(r3["avg_phi"])
        r_outs.append(r3["R_out"])
        ub_R.append(r3["ub_Rout"])

    ax2.plot(ms_2, ub_R, "s--", color="#b2182b", lw=1.6, ms=4.5, label=r"Upper bound $\sqrt{m}$")
    ax2.plot(ms_2, r_outs, "o-", color="#2166ac", lw=1.8, ms=4.8, label=r"Exact $R_{\mathrm{out}}(V)$")
    ax2.plot(ms_2, avgs, "d:", color="#762a83", lw=1.4, ms=4.0, label=r"Spherical avg $c_2 \sum \sqrt{\tau_j}$")
    ax2.plot(ms_2, r_ins, "^-", color="#1b7837", lw=1.8, ms=4.8, label=r"Exact $r_{\mathrm{in}}(V)$")
    ax2.plot(ms_2, lb_r, "v--", color="#e08214", lw=1.6, ms=4.5, label=r"Lower bound $\tau_{\max}^{-1/2} = \sqrt{m/2}$")
    ax2.set_title(r"(b) Theorem 3.1 Ellipsoid Sandwich ($d=2$ tight frames)")
    ax2.set_xlabel(r"Number of generators $m$")
    ax2.set_ylabel(r"Canonical ellipsoid scaling factor")
    ax2.grid(True, alpha=0.25, ls="--")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_renyi_ellipsoid.pdf", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: (a) Theorem 4.1(a) Marginal addition growth Delta Vol_3 vs
    # Mahalanobis Gram bounds; (b) Theorem 5.1 Mixed-volume polynomial
    # Vol_3(Z(V1) + t Z(V2)) vs Mixed-Gram lower/upper envelopes and global Gram.
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # Panel (a): Fix a 3x6 frame, add v = alpha * u along 15 angles/scales sorted by Mahalanobis norm
    rng_f2 = np.random.default_rng(99)
    V_base = np.diag([1.5, 0.9, 0.4]) @ rng_f2.normal(size=(3, 6))
    G_base = V_base @ V_base.T
    G_inv = np.linalg.inv(G_base)
    mahals, d_lbs, d_exacts, d_ubs = [], [], [], []
    for _ in range(18):
        v = rng_f2.normal(size=3)
        v = v / np.linalg.norm(v) * rng_f2.uniform(0.3, 1.8)
        m_norm = math.sqrt(float(v.T @ G_inv @ v))
        mr = marginal_addition_analysis(V_base, v, 3)
        mahals.append(m_norm)
        d_lbs.append(mr["lb"])
        d_exacts.append(mr["delta_Vk"])
        d_ubs.append(mr["ub"])
    order = np.argsort(mahals)
    mahals = np.array(mahals)[order]
    d_lbs = np.array(d_lbs)[order]
    d_exacts = np.array(d_exacts)[order]
    d_ubs = np.array(d_ubs)[order]

    ax1.fill_between(mahals, d_lbs, d_ubs, color="#d1e5f0", alpha=0.55, label=r"Theorem 4.1(a) sandwich")
    ax1.plot(mahals, d_ubs, "--", color="#b2182b", lw=1.5, label=r"Upper: $8\sqrt{\binom{6}{2}\det G}\, \|v\|_{G^{-1}}$")
    ax1.plot(mahals, d_exacts, "o-", color="#1b7837", lw=1.8, ms=4.5, label=r"Exact $\Delta\mathrm{Vol}_3(Z(V); v)$")
    ax1.plot(mahals, d_lbs, "-.", color="#2166ac", lw=1.6, label=r"Lower: $8\sqrt{\det G}\, \|v\|_{G^{-1}}$")
    ax1.set_title(r"(a) Theorem 4.1(a) Marginal Volume Growth ($d=3, m=6$)")
    ax1.set_xlabel(r"Mahalanobis norm $\|v\|_{G^{-1}} = \sqrt{v^\top G^{-1} v}$")
    ax1.set_ylabel(r"Volume increment $\Delta \mathrm{Vol}_3(Z(V); v)$")
    ax1.grid(True, alpha=0.25, ls="--")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Theorem 5.1 Minkowski sum Vol_3(Z(V1) + t Z(V2)) across t in [0, 2]
    V1 = rng_f2.normal(size=(3, 5))
    V2 = rng_f2.normal(size=(3, 5))
    ts = np.linspace(0.0, 2.0, 21)
    v_ub, v_ex, v_lb, v_gr = [], [], [], []
    for t in ts:
        r5 = mixed_volume_spectral_analysis(V1, V2, t=float(t))
        v_ub.append(r5["vol_sum_ub"])
        v_ex.append(r5["vol_sum_exact"])
        v_lb.append(r5["vol_sum_lb"])
        v_gr.append(r5["vol_sum_gram"])

    ax2.semilogy(ts, v_ub, "--", color="#b2182b", lw=1.6, label=r"Mixed-Gram upper envelope")
    ax2.semilogy(ts, v_ex, "o-", color="#1b7837", lw=2.0, ms=4.2, label=r"Exact $\mathrm{Vol}_3(Z(V_1)+t Z(V_2))$")
    ax2.semilogy(ts, v_lb, "^-", color="#2166ac", lw=1.6, ms=4.2, label=r"Mixed-Gram lower: $8\sum t^k \sqrt{c_k}$")
    ax2.semilogy(ts, v_gr, "d:", color="#e08214", lw=1.5, ms=4.0, label=r"Global Gram floor: $8\sqrt{\det(G_1+t^2 G_2)}$")
    ax2.set_title(r"(b) Theorem 5.1 Mixed-Volume Envelopes ($d=3, m_1=m_2=5$)")
    ax2.set_xlabel(r"Minkowski scaling parameter $t$")
    ax2.set_ylabel(r"Zonotope volume $\mathrm{Vol}_3(Z(V_1)+t Z(V_2))$")
    ax2.grid(True, which="both", alpha=0.25, ls="--")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_leverage_mixed.pdf", bbox_inches="tight")
    plt.close(fig)
    print("FIGURES_OK")


if __name__ == "__main__":
    main()
