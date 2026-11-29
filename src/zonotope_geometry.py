"""Exact zonotope intrinsic-volume, Renyi-entropy, leverage-ellipsoid,
marginal Steiner-Gram, and mixed-volume spectral geometry verification library.

Implements all exact formulas and non-asymptotic bounds of:
  ARR-2026-07YK8GG6HH8RKRPT (Track AA)
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

import numpy as np


def gram_matrix(V: np.ndarray) -> np.ndarray:
    """Return G = V V^T for generator matrix V of shape (d, m)."""
    return V @ V.T


def elementary_symmetric(vals: np.ndarray, k: int) -> float:
    """Exact k-th elementary symmetric polynomial e_k(vals) via DP."""
    if k == 0:
        return 1.0
    if k < 0 or k > len(vals):
        return 0.0
    dp = np.zeros(k + 1, dtype=np.float64)
    dp[0] = 1.0
    for x in vals:
        for j in range(k, 0, -1):
            dp[j] += dp[j - 1] * float(x)
    return float(dp[k])


def k_minor_vols(V: np.ndarray, k: int) -> np.ndarray:
    """Return array of sqrt(det(V_T^T V_T)) >= 0 for all k-subsets T of columns of V
    computed directly via singular values (or |det| when k == d) to avoid sqrt(1e-16) loss."""
    d, m = V.shape
    if k == 0:
        return np.array([1.0], dtype=np.float64)
    if k > min(d, m):
        return np.array([], dtype=np.float64)
    out: List[float] = []
    for comb in itertools.combinations(range(m), k):
        VT = V[:, comb]
        if k == d:
            out.append(abs(float(np.linalg.det(VT))))
        elif k == 1:
            out.append(float(np.linalg.norm(VT)))
        else:
            sv = np.linalg.svd(VT, compute_uv=False)
            out.append(float(np.prod(sv)))
    return np.array(out, dtype=np.float64)


def k_minor_gram_dets(V: np.ndarray, k: int) -> np.ndarray:
    """Return array of det(V_T^T V_T) >= 0 for all k-subsets T of columns of V."""
    vols = k_minor_vols(V, k)
    return vols * vols


def intrinsic_volume_exact(V: np.ndarray, k: int) -> float:
    """Exact k-th intrinsic volume V_k(Z(V)) = 2^k * sum_{|T|=k} sqrt(det(V_T^T V_T))."""
    vols = k_minor_vols(V, k)
    return float((2.0 ** k) * np.sum(vols))


def renyi_entropy_analysis(V: np.ndarray, k: int, tol: float = 1e-14) -> Dict[str, float]:
    """Compute exact k-DPP distribution, e_k(lambda(G)), H_{1/2}, H_1, p_max, N_k,
    and all bounds of Theorem 2.1."""
    d, m = V.shape
    G = gram_matrix(V)
    eigvals = np.maximum(0.0, np.linalg.eigvalsh(G))
    ek = elementary_symmetric(eigvals, k)
    dets = k_minor_gram_dets(V, k)
    sum_dets = float(np.sum(dets))
    Vk = float((2.0 ** k) * np.sum(np.sqrt(dets)))

    p = dets / sum_dets
    pos = p[p > tol]
    N_k = int(len(pos))
    p_max = float(np.max(p))
    H_half = float(2.0 * np.log(np.sum(np.sqrt(pos))))
    H_1 = float(-np.sum(pos * np.log(pos)))

    scale = (2.0 ** k) * math.sqrt(ek)
    lb_pmax = scale / math.sqrt(p_max)
    lb_H1 = scale * math.exp(0.5 * H_1)
    exact_renyi = scale * math.exp(0.5 * H_half)
    ub_Nk = scale * math.sqrt(N_k)
    ub_comb = scale * math.sqrt(math.comb(m, k))

    col_norms = np.linalg.norm(V, axis=0)
    ub_hadamard = (2.0 ** k) * elementary_symmetric(col_norms, k)
    ub_maclaurin = (2.0 ** k) * math.comb(m, k) * ((float(np.mean(col_norms))) ** k)

    return {
        "Vk": Vk,
        "ek": ek,
        "sum_dets": sum_dets,
        "N_k": float(N_k),
        "p_max": p_max,
        "H_half": H_half,
        "H_1": H_1,
        "lb_gram": scale,
        "lb_pmax": lb_pmax,
        "lb_H1": lb_H1,
        "exact_renyi": exact_renyi,
        "ub_Nk": ub_Nk,
        "ub_comb": ub_comb,
        "ub_hadamard": ub_hadamard,
        "ub_maclaurin": ub_maclaurin,
    }


def unit_sphere_constant_cd(d: int) -> float:
    """Exact c_d = int_{S^{d-1}} |w_1| d sigma(w) = Gamma(d/2) / (sqrt(pi) * Gamma((d+1)/2))."""
    return math.gamma(0.5 * d) / (math.sqrt(math.pi) * math.gamma(0.5 * (d + 1)))


def unit_ball_volume(d: int) -> float:
    """Exact volume omega_d = pi^{d/2} / Gamma(d/2 + 1) of the unit Euclidean ball."""
    return (math.pi ** (0.5 * d)) / math.gamma(0.5 * d + 1.0)


def leverage_scores(V: np.ndarray) -> np.ndarray:
    """Exact statistical leverage scores tau_j = v_j^T (V V^T)^{-1} v_j for full-rank V."""
    G = gram_matrix(V)
    G_inv = np.linalg.inv(G)
    return np.einsum("ij,ik,kj->j", V, G_inv, V)


def whitened_frame(V: np.ndarray) -> np.ndarray:
    """Return U = G^{-1/2} V satisfying U U^T = I_d and ||u_j||_2^2 = tau_j."""
    G = gram_matrix(V)
    eigvals, eigvecs = np.linalg.eigh(G)
    G_inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
    return G_inv_sqrt @ V


def exact_support_extrema_whitened(
    V: np.ndarray, rng: np.random.Generator | None = None
) -> Tuple[float, float]:
    """Compute exact (for d=2) or high-accuracy multi-start + hyperplane-normal
    r_in(V) = min_{||w||=1} ||U^T w||_1 and R_out(V) = max_{||w||=1} ||U^T w||_1.

    For R_out(V), max_{||w||=1} sum_j |<u_j, w>| = max_{s in {-1,+1}^m} ||U s||_2
    which is EXACT for m <= 16 by sign enumeration!
    For r_in(V), the minimum of the piecewise-linear convex function ||U^T w||_1
    on S^{d-1} is attained either at a facet normal (nullspace of d-1 columns of U)
    or at a smooth critical point where w is proportional to U s on the active orthant;
    we evaluate ALL (d-1)-column hyperplane normals plus sign vectors plus random restarts.
    """
    U = whitened_frame(V)
    d, m = U.shape

    # Exact R_out via sign enumeration when m <= 16 (modulo global sign -> 2^{m-1})
    if m <= 16:
        best_R = 0.0
        for mask in range(1 << (m - 1)):
            signs = np.ones(m, dtype=np.float64)
            for j in range(1, m):
                if (mask >> (j - 1)) & 1:
                    signs[j] = -1.0
            norm_val = float(np.linalg.norm(U @ signs))
            if norm_val > best_R:
                best_R = norm_val
        R_out = best_R
    else:
        if rng is None:
            rng = np.random.default_rng(0)
        W = rng.normal(size=(d, 4000))
        W /= np.linalg.norm(W, axis=0, keepdims=True)
        R_out = float(np.max(np.sum(np.abs(U.T @ W), axis=0)))

    # r_in: check all (d-1)-column nullspace unit vectors (exact for all minima
    # lying on boundary hyperplanes, and exact globally for d=2)
    candidates: List[np.ndarray] = []
    for comb in itertools.combinations(range(m), d - 1):
        sub = U[:, comb].T  # shape (d-1, d)
        _, _, vt = np.linalg.svd(sub)
        w = vt[-1]
        nrm = float(np.linalg.norm(w))
        if nrm > 1e-14:
            candidates.append(w / nrm)

    # Also include normalized columns and coordinate directions and random directions
    for j in range(m):
        nrm = float(np.linalg.norm(U[:, j]))
        if nrm > 1e-14:
            candidates.append(U[:, j] / nrm)
    if rng is None:
        rng = np.random.default_rng(0)
    W_rand = rng.normal(size=(d, 1000))
    W_rand /= np.linalg.norm(W_rand, axis=0, keepdims=True)
    for idx in range(W_rand.shape[1]):
        candidates.append(W_rand[:, idx])

    W_mat = np.column_stack(candidates)
    vals = np.sum(np.abs(U.T @ W_mat), axis=0)
    r_in = float(np.min(vals))
    return r_in, R_out


def ellipsoid_sandwich_analysis(
    V: np.ndarray, rng: np.random.Generator | None = None
) -> Dict[str, float]:
    """Compute all quantities and bounds of Theorem 3.1."""
    d, m = V.shape
    taus = leverage_scores(V)
    tau_max = float(np.max(taus))
    sum_sqrt_tau = float(np.sum(np.sqrt(np.maximum(0.0, taus))))
    cd = unit_sphere_constant_cd(d)
    r_in, R_out = exact_support_extrema_whitened(V, rng=rng)

    lb_rin = 1.0 / math.sqrt(tau_max)
    avg_phi = cd * sum_sqrt_tau
    ub_Rout = min(math.sqrt(m), sum_sqrt_tau)
    ratio_bound = min(math.sqrt(m * tau_max), math.sqrt(tau_max) * sum_sqrt_tau)

    det_G = float(np.linalg.det(gram_matrix(V)))
    omega_d = unit_ball_volume(d)
    vol_Z = intrinsic_volume_exact(V, d)
    vol_E = omega_d * math.sqrt(det_G)

    return {
        "tau_sum": float(np.sum(taus)),
        "tau_max": tau_max,
        "sum_sqrt_tau": sum_sqrt_tau,
        "lb_rin": lb_rin,
        "r_in": r_in,
        "avg_phi": avg_phi,
        "R_out": R_out,
        "ub_Rout": ub_Rout,
        "aspect_ratio": R_out / r_in,
        "aspect_ratio_bound": ratio_bound,
        "vol_Z": vol_Z,
        "vol_E": vol_E,
        "vol_lb_tau": (tau_max ** (-0.5 * d)) * vol_E,
        "vol_ub_Rout": (ub_Rout ** d) * vol_E,
        "mean_width_exact": 2.0 * cd * float(np.sum(np.linalg.norm(V, axis=0))),
    }


def marginal_addition_analysis(V: np.ndarray, v: np.ndarray, k: int) -> Dict[str, float]:
    """Compute exact marginal addition increment Delta V_k(Z(V); v) and all bounds of Theorem 4.1(a)."""
    d, m = V.shape
    v_col = v.reshape(d, 1)
    V_aug = np.hstack([V, v_col])
    Vk_before = intrinsic_volume_exact(V, k)
    Vk_after = intrinsic_volume_exact(V_aug, k)
    delta_Vk = Vk_after - Vk_before

    # Direct sum over (k-1)-subsets of V paired with v (using SVD to preserve full precision)
    sq_sum = 0.0
    lin_sum = 0.0
    for comb in itertools.combinations(range(m), k - 1):
        sub = np.hstack([V[:, comb], v_col]) if k > 1 else v_col
        if k == d:
            vol_val = abs(float(np.linalg.det(sub)))
        elif k == 1:
            vol_val = float(np.linalg.norm(sub))
        else:
            vol_val = float(np.prod(np.linalg.svd(sub, compute_uv=False)))
        sq_sum += vol_val * vol_val
        lin_sum += vol_val
    delta_Vk_direct = (2.0 ** k) * lin_sum

    G = gram_matrix(V)
    G_aug = gram_matrix(V_aug)
    ek_before = elementary_symmetric(np.maximum(0.0, np.linalg.eigvalsh(G)), k)
    ek_after = elementary_symmetric(np.maximum(0.0, np.linalg.eigvalsh(G_aug)), k)
    ek_diff = max(0.0, ek_after - ek_before)

    lb = (2.0 ** k) * math.sqrt(ek_diff)
    ub = (2.0 ** k) * math.sqrt(math.comb(m, k - 1) * ek_diff)

    res = {
        "delta_Vk": delta_Vk,
        "delta_Vk_direct": delta_Vk_direct,
        "sq_sum": sq_sum,
        "ek_diff": ek_diff,
        "lb": lb,
        "ub": ub,
    }
    if k == d:
        det_G = float(np.linalg.det(G))
        mahal = float((v_col.T @ np.linalg.inv(G) @ v_col).item())
        res["mdl_diff"] = det_G * mahal
    return res


def leverage_sharpened_floor_analysis(V: np.ndarray, k: int) -> Dict[str, float]:
    """Compute Euler leave-one-out sum and leverage-sharpened intrinsic-volume floor (Theorem 4.1(b))."""
    d, m = V.shape
    G = gram_matrix(V)
    ek = elementary_symmetric(np.maximum(0.0, np.linalg.eigvalsh(G)), k)
    Vk = intrinsic_volume_exact(V, k)

    loo_deltas = []
    w_k = []
    for j in range(m):
        V_minus = np.delete(V, j, axis=1)
        Vk_minus = intrinsic_volume_exact(V_minus, k) if m - 1 >= k else 0.0
        loo_deltas.append(Vk - Vk_minus)
        G_minus = gram_matrix(V_minus) if m > 1 else np.zeros((d, d))
        ek_minus = elementary_symmetric(np.maximum(0.0, np.linalg.eigvalsh(G_minus)), k)
        w_k.append(max(0.0, (ek - ek_minus) / ek))

    w_arr = np.array(w_k, dtype=np.float64)
    euler_sum = float(np.sum(loo_deltas))
    lb_sharpened = ((2.0 ** k) / k) * float(np.sum(np.sqrt(w_arr))) * math.sqrt(ek)
    lb_naive = (2.0 ** k) * math.sqrt(ek)

    res = {
        "Vk": Vk,
        "euler_sum": euler_sum,
        "k_Vk": k * Vk,
        "w_sum": float(np.sum(w_arr)),
        "lb_sharpened": lb_sharpened,
        "lb_naive": lb_naive,
        "gain_factor": lb_sharpened / lb_naive,
    }
    if k == d:
        taus = leverage_scores(V)
        res["lb_tau_formula"] = ((2.0 ** d) / d) * float(np.sum(np.sqrt(np.maximum(0.0, taus)))) * math.sqrt(float(np.linalg.det(G)))
    return res


def mixed_volume_spectral_analysis(V1: np.ndarray, V2: np.ndarray, t: float = 1.0) -> Dict[str, object]:
    """Compute exact mixed volumes M_k(V1, V2), generalized-eigenvalue coefficients c_k(G1, G2),
    Newton ultra-log-concavity ratios, and Minkowski-sum sandwiches (Theorem 5.1)."""
    d, m1 = V1.shape
    _, m2 = V2.shape
    G1 = gram_matrix(V1)
    G2 = gram_matrix(V2)
    eigvals1, eigvecs1 = np.linalg.eigh(G1)
    G1_inv_sqrt = (eigvecs1 / np.sqrt(eigvals1)) @ eigvecs1.T
    M_gen = G1_inv_sqrt @ G2 @ G1_inv_sqrt
    gammas = np.maximum(0.0, np.linalg.eigvalsh(M_gen))
    det_G1 = float(np.linalg.det(G1))

    M_k = []
    sq_k = []
    c_k = []
    N_k = []
    lb_k = []
    ub_Nk = []
    ub_comb = []

    for k in range(d + 1):
        sum_abs = 0.0
        sum_sq = 0.0
        cnt_nz = 0
        for s1 in itertools.combinations(range(m1), d - k):
            for s2 in itertools.combinations(range(m2), k):
                cols = []
                if d - k > 0:
                    cols.append(V1[:, s1])
                if k > 0:
                    cols.append(V2[:, s2])
                mat = np.hstack(cols)
                dv = abs(float(np.linalg.det(mat)))
                sum_abs += dv
                sum_sq += dv * dv
                if dv > 1e-13:
                    cnt_nz += 1
        mk_val = (2.0 ** d) * sum_abs
        ck_val = det_G1 * elementary_symmetric(gammas, k)
        M_k.append(mk_val)
        sq_k.append(sum_sq)
        c_k.append(ck_val)
        N_k.append(cnt_nz)
        lb_k.append((2.0 ** d) * math.sqrt(max(0.0, ck_val)))
        ub_Nk.append((2.0 ** d) * math.sqrt(max(0.0, cnt_nz * ck_val)))
        ub_comb.append((2.0 ** d) * math.sqrt(max(0.0, math.comb(m1, d - k) * math.comb(m2, k) * ck_val)))

    # Newton ultra-log-concavity checks: bar_c_k^2 >= bar_c_{k-1} * bar_c_{k+1}
    bar_c = [c_k[k] / math.comb(d, k) for k in range(d + 1)]
    newton_margins = [bar_c[k] * bar_c[k] - bar_c[k - 1] * bar_c[k + 1] for k in range(1, d)]

    vol_sum_exact = intrinsic_volume_exact(np.hstack([V1, t * V2]), d)
    vol_sum_poly = sum((t ** k) * M_k[k] for k in range(d + 1))
    vol_sum_lb = sum((t ** k) * lb_k[k] for k in range(d + 1))
    vol_sum_ub = sum((t ** k) * ub_comb[k] for k in range(d + 1))
    vol_sum_gram = (2.0 ** d) * math.sqrt(max(0.0, float(np.linalg.det(G1 + (t * t) * G2))))

    return {
        "M_k": M_k,
        "sq_k": sq_k,
        "c_k": c_k,
        "N_k": N_k,
        "lb_k": lb_k,
        "ub_Nk": ub_Nk,
        "ub_comb": ub_comb,
        "newton_margins": newton_margins,
        "vol_sum_exact": vol_sum_exact,
        "vol_sum_poly": vol_sum_poly,
        "vol_sum_lb": vol_sum_lb,
        "vol_sum_ub": vol_sum_ub,
        "vol_sum_gram": vol_sum_gram,
    }
