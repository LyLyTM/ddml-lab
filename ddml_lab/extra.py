"""Float Monte Carlo layer: large-n scaling, cross-fitting, leverage.

Only used where exact enumeration is infeasible; every MC number in the
benchmark is cross-checked against exact moments at small n in tests.
"""
import random
from fractions import Fraction
from math import sqrt

from .core import estimators, jackknife_u3_alg1, kernel, theta0

F = Fraction


def _float_atoms(atoms):
    out = []
    for a in atoms:
        out.append({"x": float(a["x"]), "p": float(a["p"]),
                    "g0": float(a["g0"]), "r": float(a["r"]),
                    "ghat": float(a["ghat"]),
                    "b": tuple(float(v) for v in a["b"]),
                    "ys": [(float(y), float(py)) for y, py in a["ys"]]})
    return out


def _draw(rng, fatoms):
    u, acc = rng.random(), 0.0
    for ai, a in enumerate(fatoms):
        acc += a["p"]
        if u <= acc:
            v, acc2 = rng.random(), 0.0
            for y, py in a["ys"]:
                acc2 += py
                if v <= acc2:
                    return ai, y
            return ai, a["ys"][-1][0]
    a = fatoms[-1]
    return len(fatoms) - 1, a["ys"][-1][0]


def mc_moments(atoms, M, phi, n, reps=400, seed=7, clip=None):
    """Float MC bias/RMSE; phi must accept floats (polynomials do)."""
    fatoms = _float_atoms(atoms)
    fM = [[float(v) for v in row] for row in M]
    th = float(theta0(atoms, phi))
    rng = random.Random(seed)
    sums, sq = {}, {}
    for _ in range(reps):
        sample = [_draw(rng, fatoms) for _ in range(n)]
        est = estimators(sample, fatoms, fM, phi, clip=clip)
        for nm, v in est.items():
            sums[nm] = sums.get(nm, 0.0) + float(v)
            sq[nm] = sq.get(nm, 0.0) + (float(v) - th) ** 2
    return {"theta": th,
            **{nm: {"bias": sums[nm] / reps - th,
                    "rmse": sqrt(sq[nm] / reps)} for nm in sums}}


def crossfit_exact(fold_atoms, fold_M, phi, fold_ns):
    """Exact moments of the K-fold cross-fitted U3/DML (Alg.1 step 5).

    Enumerates each fold's multisets independently and convolves; fold
    pilots may differ.  Also pooled jackknife SE coverage for U3.
    """
    from itertools import combinations_with_replacement
    from math import factorial

    from .core import obs_types
    th = theta0(fold_atoms[0], phi)
    n_tot = sum(fold_ns)
    # per-fold distribution: list of (weight, dml, u3, jack_var)
    fold_dists = []
    for atoms, M, n in zip(fold_atoms, fold_M, fold_ns):
        types = obs_types(atoms)
        dist = []
        for combo in combinations_with_replacement(range(len(types)), n):
            counts = {}
            for c in combo:
                counts[c] = counts.get(c, 0) + 1
            w = F(factorial(n))
            for c, cnt in counts.items():
                w = w / factorial(cnt) * types[c][1] ** cnt
            sample = [types[c][0] for c in combo]
            est = estimators(sample, atoms, M, phi)
            vj = jackknife_u3_alg1(sample, atoms, M, phi)[0] if n >= 4 else F(0)
            dist.append((w, est["dml"], est["u3"], vj))
        fold_dists.append(dist)
    agg = {"dml": [F(0), F(0)], "u3": [F(0), F(0)]}
    cov = F(0)

    def rec(i, w, dml, u3, var_pool):
        nonlocal cov
        if i == len(fold_dists):
            for nm, v in (("dml", dml), ("u3", u3)):
                agg[nm][0] += w * v
                agg[nm][1] += w * (v - th) ** 2
            half = 1.959964 * sqrt(float(var_pool)) if var_pool > 0 else 0.0
            if abs(float(u3 - th)) <= half:
                cov += w
            return
        wt = F(fold_ns[i], n_tot)
        for w2, d2, u2, vj in fold_dists[i]:
            rec(i + 1, w * w2, dml + wt * d2, u3 + wt * u2,
                var_pool + wt * wt * vj)

    rec(0, F(1), F(0), F(0), F(0))
    out = {"theta": th, "jack_coverage": cov}
    for nm, (mean, mse) in agg.items():
        out[nm] = {"mean": mean, "bias": mean - th, "mse": mse,
                   "var": mse - (mean - th) ** 2}
    return out


def leverage(atoms, M):
    """K(x,x) per atom type: the Sec. 2.2 diagnostic max_i K(X_i,X_i)."""
    return [kernel(a["b"], M, a["b"]) for a in atoms]
