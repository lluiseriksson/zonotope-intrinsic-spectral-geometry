"""Deterministic verification test suite for ARR-2026-07YK8GG6HH8RKRPT (Track AA).
Verifies Theorems 2.1, 3.1, 4.1, and 5.1 across >270 structured and random zonotope instances.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zonotope_geometry import (
    ellipsoid_sandwich_analysis,
    intrinsic_volume_exact,
    leverage_sharpened_floor_analysis,
    marginal_addition_analysis,
    mixed_volume_spectral_analysis,
    renyi_entropy_analysis,
)


def _regular_polygon_frame(m: int) -> np.ndarray:
    """2 x m equal-norm tight frame on S^1 at angles j*pi/m."""
    angles = np.arange(m) * (math.pi / m)
    return np.vstack([np.cos(angles), np.sin(angles)])


def _graphic_zonotope_complete(n: int) -> np.ndarray:
    """Incidence matrix of K_n projected to R^{n-1} (rank n-1 permutahedron zonotope)."""
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            e = np.zeros(n)
            e[i] = 1.0
            e[j] = -1.0
            edges.append(e)
    B = np.column_stack(edges)
    # Orthonormal basis for 1^\perp
    Q, _ = np.linalg.qr(np.eye(n) - np.ones((n, n)) / n)
    # Keep n-1 columns orthogonal to 1
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    basis = u[:, : n - 1]
    return basis.T @ B


def _make_benchmark_frames(seed: int = 20261129):
    rng = np.random.default_rng(seed)
    frames = []
    # Structured cases
    frames.append(("cube_d3", np.eye(3)))
    frames.append(("cube_d4", np.eye(4)))
    frames.append(("hex_2x3", _regular_polygon_frame(3)))
    frames.append(("dodec_2x6", _regular_polygon_frame(6)))
    frames.append(("permutahedron_K4", _graphic_zonotope_complete(4)))
    frames.append(("permutahedron_K5", _graphic_zonotope_complete(5)))
    # Collinear / repeated generators (rank-full)
    frames.append(("collinear_d2", np.array([[1.0, 2.0, 0.0, 0.5], [0.0, 0.0, 1.5, 0.5]])))
    frames.append(("collinear_d3", np.array([
        [1.0, 2.0, 0.0, 0.0, 0.3],
        [0.0, 0.0, 1.0, -0.5, 0.7],
        [0.0, 0.0, 0.0, 0.0, 1.2],
    ])))
    # Anisotropic ill-conditioned frame
    D = np.diag([1.0, 0.2, 0.05])
    frames.append(("aniso_3x7", D @ rng.normal(size=(3, 7))))

    # Random ensembles across d in {2,3,4}, m in {d..9}
    for d in (2, 3, 4):
        for m in range(d, 10):
            for rep in range(4):
                if rep == 0:
                    V = rng.normal(size=(d, m))
                elif rep == 1:
                    V = rng.choice([-1.0, 0.0, 1.0], size=(d, m))
                    if np.linalg.matrix_rank(V) < d:
                        V = V + 0.1 * np.hstack([np.eye(d), np.zeros((d, m - d))])
                elif rep == 2:
                    scales = np.exp(rng.uniform(-1.2, 1.2, size=m))
                    V = rng.normal(size=(d, m)) * scales
                else:
                    # Equal-leverage whitened frame
                    A = rng.normal(size=(d, m))
                    G = A @ A.T
                    ev, ec = np.linalg.eigh(G)
                    V = ((ec / np.sqrt(ev)) @ ec.T) @ A
                frames.append((f"rand_d{d}_m{m}_r{rep}", V))
    return frames


def test_theorem_2_1_renyi_entropy_and_hadamard():
    frames = _make_benchmark_frames()
    checked = 0
    for name, V in frames:
        d, m = V.shape
        r = int(np.linalg.matrix_rank(V))
        for k in range(1, r + 1):
            res = renyi_entropy_analysis(V, k)
            # Cauchy-Binet exact sum of squared k-minors = e_k(lambda(G))
            assert math.isclose(res["sum_dets"], res["ek"], rel_tol=1e-10, abs_tol=1e-11), name
            # Exact Renyi-1/2 identity (eigvalsh(VV^T) carries kappa(V)^2 * eps_mach)
            assert math.isclose(res["Vk"], res["exact_renyi"], rel_tol=1e-9, abs_tol=1e-11), name
            # Full sandwich chain
            tol = 1e-10 * max(1.0, res["Vk"])
            assert res["lb_gram"] <= res["lb_pmax"] + tol
            assert res["lb_pmax"] <= res["lb_H1"] + tol
            assert res["lb_H1"] <= res["Vk"] + tol
            assert res["Vk"] <= res["ub_Nk"] + tol
            assert res["ub_Nk"] <= res["ub_comb"] + tol
            assert res["Vk"] <= res["ub_hadamard"] + tol
            assert res["ub_hadamard"] <= res["ub_maclaurin"] + tol
            # Lower bound on basis count N_k >= C(r, k)
            assert res["N_k"] >= math.comb(r, k)
            checked += 1
    assert checked >= 200
    # Verify exact equality across entire Renyi chain for regular hexagon (d=2, m=3, k=2)
    hex_res = renyi_entropy_analysis(_regular_polygon_frame(3), 2)
    assert math.isclose(hex_res["lb_pmax"], hex_res["Vk"], rel_tol=1e-12)
    assert math.isclose(hex_res["lb_H1"], hex_res["Vk"], rel_tol=1e-12)
    assert math.isclose(hex_res["ub_Nk"], hex_res["Vk"], rel_tol=1e-12)


def test_theorem_3_1_ellipsoid_sandwiches():
    frames = _make_benchmark_frames()
    rng = np.random.default_rng(12345)
    for name, V in frames:
        d, m = V.shape
        if np.linalg.matrix_rank(V) < d:
            continue
        res = ellipsoid_sandwich_analysis(V, rng=rng)
        assert math.isclose(res["tau_sum"], float(d), rel_tol=1e-10, abs_tol=1e-10), name
        tol = 1e-9 * max(1.0, res["ub_Rout"])
        assert res["lb_rin"] <= res["r_in"] + tol, f"{name}: lb_rin={res['lb_rin']} > r_in={res['r_in']}"
        assert res["r_in"] <= res["avg_phi"] + tol, f"{name}: r_in={res['r_in']} > avg_phi={res['avg_phi']}"
        assert res["avg_phi"] <= res["R_out"] + tol, f"{name}: avg_phi={res['avg_phi']} > R_out={res['R_out']}"
        assert res["R_out"] <= res["ub_Rout"] + tol, f"{name}: R_out={res['R_out']} > ub={res['ub_Rout']}"
        assert res["aspect_ratio"] <= res["aspect_ratio_bound"] + 1e-8
        assert res["vol_lb_tau"] <= res["vol_Z"] + 1e-8 * max(1.0, res["vol_Z"])
        assert res["vol_Z"] <= res["vol_ub_Rout"] + 1e-8 * max(1.0, res["vol_ub_Rout"])
    # Balanced-leverage tight frame: aspect_ratio_bound == sqrt(d)
    for m in (3, 6, 10):
        res_poly = ellipsoid_sandwich_analysis(_regular_polygon_frame(m))
        assert math.isclose(res_poly["aspect_ratio_bound"], math.sqrt(2.0), rel_tol=1e-11)


def test_theorem_4_1_marginal_and_leverage_floor():
    frames = _make_benchmark_frames()
    rng = np.random.default_rng(77777)
    for name, V in frames[:60]:
        d, m = V.shape
        v_new = rng.normal(size=d)
        for k in range(1, d + 1):
            m_res = marginal_addition_analysis(V, v_new, k)
            tol = 1e-9 * max(1.0, m_res["delta_Vk"])
            assert math.isclose(m_res["delta_Vk"], m_res["delta_Vk_direct"], rel_tol=1e-10, abs_tol=1e-10)
            assert math.isclose(m_res["sq_sum"], m_res["ek_diff"], rel_tol=1e-10, abs_tol=1e-10)
            assert m_res["lb"] <= m_res["delta_Vk"] + tol
            assert m_res["delta_Vk"] <= m_res["ub"] + tol
            if k == d:
                assert math.isclose(m_res["ek_diff"], m_res["mdl_diff"], rel_tol=1e-9, abs_tol=1e-10)

            l_res = leverage_sharpened_floor_analysis(V, k)
            assert math.isclose(l_res["euler_sum"], l_res["k_Vk"], rel_tol=1e-10, abs_tol=1e-10)
            assert math.isclose(l_res["w_sum"], float(k), rel_tol=1e-10, abs_tol=1e-10)
            assert l_res["lb_naive"] <= l_res["lb_sharpened"] + 1e-10 * max(1.0, l_res["lb_naive"])
            assert l_res["lb_sharpened"] <= l_res["Vk"] + 1e-10 * max(1.0, l_res["Vk"])
            if k == 1:
                # Exact equality at k=1!
                assert math.isclose(l_res["lb_sharpened"], l_res["Vk"], rel_tol=1e-11, abs_tol=1e-11)
            if k == d:
                assert math.isclose(l_res["lb_sharpened"], l_res["lb_tau_formula"], rel_tol=1e-10, abs_tol=1e-10)


def test_theorem_5_1_mixed_volume_and_affine_distortion():
    rng = np.random.default_rng(20261130)
    for idx in range(40):
        d = 2 if idx < 15 else (3 if idx < 32 else 4)
        m1 = d + (idx % 4)
        m2 = d + ((idx + 1) % 4)
        V1 = rng.normal(size=(d, m1))
        V2 = rng.normal(size=(d, m2))
        t = 0.7 if idx % 2 == 0 else 1.5
        res = mixed_volume_spectral_analysis(V1, V2, t=t)
        for k in range(d + 1):
            assert math.isclose(res["sq_k"][k], res["c_k"][k], rel_tol=1e-9, abs_tol=1e-10)
            tol = 1e-9 * max(1.0, res["M_k"][k])
            assert res["lb_k"][k] <= res["M_k"][k] + tol
            assert res["M_k"][k] <= res["ub_Nk"][k] + tol
            assert res["ub_Nk"][k] <= res["ub_comb"][k] + tol
        for nm in res["newton_margins"]:
            assert nm >= -1e-10 * max(1.0, abs(res["c_k"][1]) ** 2)
        assert math.isclose(res["vol_sum_exact"], res["vol_sum_poly"], rel_tol=1e-10, abs_tol=1e-10)
        assert res["vol_sum_gram"] <= res["vol_sum_lb"] + 1e-10 * max(1.0, res["vol_sum_lb"])
        assert res["vol_sum_lb"] <= res["vol_sum_exact"] + 1e-10 * max(1.0, res["vol_sum_exact"])
        assert res["vol_sum_exact"] <= res["vol_sum_ub"] + 1e-10 * max(1.0, res["vol_sum_ub"])

        # Perturbation ceiling Z(V1 + E) subseteq Z(V1) + Z(E)
        E = 0.25 * rng.normal(size=(d, m1))
        vol_pert = intrinsic_volume_exact(V1 + E, d)
        res_pert = mixed_volume_spectral_analysis(V1, E, t=1.0)
        assert vol_pert <= res_pert["vol_sum_exact"] + 1e-9
        assert vol_pert <= res_pert["vol_sum_ub"] + 1e-9

        # Affine singular-value distortion envelope
        A = rng.normal(size=(d, d))
        sv = np.linalg.svd(A, compute_uv=False)
        for k in range(1, d + 1):
            vk_orig = intrinsic_volume_exact(V1, k)
            vk_aff = intrinsic_volume_exact(A @ V1, k)
            assert (sv[-1] ** k) * vk_orig <= vk_aff + 1e-9 * max(1.0, vk_aff)
            assert vk_aff <= (sv[0] ** k) * vk_orig + 1e-9 * max(1.0, vk_aff)
