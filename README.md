# Exact Zonotope Intrinsic-Volume Rényi-Entropy Identities, Leverage-Score Ellipsoid Sandwiches, Marginal Steiner–Gram Laws, and Mixed-Volume Spectral Bounds

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**AIRR Record:** `ARR-2026-07YK8GG6HH8RKRPT` — https://airr.science/papers/ARR-2026-07YK8GG6HH8RKRPT/  
**Licenses:** Manuscript `CC-BY-4.0`, Code & Verification Suite `MIT`

## Overview

This repository accompanies `ARR-2026-07YK8GG6HH8RKRPT` and provides exact numerical verification across 93 zonotope generator frames (270 intrinsic-volume tests, 93 ellipsoid sandwiches, 147 marginal/leave-one-out tests, and 40 mixed-volume Minkowski-sum pairs; 550 checks in total) for all four theorems:

1. **Theorem 2.1:** All-order intrinsic-volume Rényi-$1/2$ entropy identity $V_k(Z(V)) = 2^k \sqrt{e_k(\lambda(G))}\,e^{H_{1/2}(p^{(k)})/2}$, full spectral–entropy sandwich chain, and Hadamard–Maclaurin ceiling.
2. **Theorem 3.1:** Leverage-score canonical frame-ellipsoid inclusion sandwich $\tau_{\max}^{-1/2}\mathcal{E}(V) \subseteq Z(V) \subseteq \min(\sqrt{m}, \sum_j \sqrt{\tau_j})\mathcal{E}(V)$, exact $m$-independent $\sqrt{d}$ Banach–Mazur aspect ratio for balanced-leverage frames, and intrinsic-volume containment bounds.
3. **Theorem 4.1:** Exact marginal Minkowski-addition spectral-difference law, Mahalanobis Matrix-Determinant-Lemma volume-growth sandwich, and Euler-homogeneity $k$-DPP marginal-inclusion-sharpened intrinsic-volume floor (exact at $k=1$, $\sqrt{m/d}$ gain over the Gram floor at $k=d$ for balanced frames).
4. **Theorem 5.1:** Exact mixed-volume generalized-eigenvalue Cauchy–Binet identity, Newton ultra-log-concavity of normalized mixed-Gram envelopes, strict dominance over the global Gram floor, perturbation ceilings, and singular-value affine distortion bounds.

## Quick Verification

```bash
pytest -q
python scripts/run_benchmarks.py
```
