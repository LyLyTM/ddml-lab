"""15-table benchmark. Exact Fraction enumeration unless marked MC."""
import os
import sys
from fractions import Fraction as F
from math import sqrt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ddml_lab.core import (PHI, analytic_expectations, basis_const,
                           basis_full, basis_linear, basis_quad,
                           capture_ratio, default_atoms, entropy_atoms,
                           exact_moments, make_atoms, ridge_M, theta0)
from ddml_lab.extra import crossfit_exact, leverage, mc_moments

NAMES = ["plugin", "dml", "u2", "u3", "naive", "jloo"]


def rmse(ex, k):
    return sqrt(float(ex[k]["mse"]))


def row(label, ex, names=NAMES):
    print(f"{label:34s} " + " ".join(
        f"{k}={float(ex[k]['bias']):+.4f}/{rmse(ex, k):.4f}" for k in names))


print("== 1. Working-space capture and exact bias (analytic, = enumeration) ==")
for basis in ("const", "linear", "quad"):
    atoms = default_atoms(basis)
    M = ridge_M(atoms)
    print(f"{basis:7s} capture={float(capture_ratio(atoms, M)):.4f} "
          f"maxKii={float(max(leverage(atoms, M))):.3f}")
    for name in ("square", "cubic", "quartic"):
        an = analytic_expectations(atoms, M, PHI[name])
        th = theta0(atoms, PHI[name])
        print(f"  {name:8s} " + " ".join(
            f"{k}={float(an[k] - th):+.5f}" for k in an))

print("\n== 2. Exact bias/RMSE vs n, square, quad basis (Tr=r), sigma=1/4 ==")
atoms = default_atoms("quad", sigma=F(1, 4))
for n in (4, 6, 8):
    row(f"n={n}", exact_moments(atoms, ridge_M(atoms), PHI["square"], n))

print("\n== 3. Exact bias/RMSE vs n, square, linear basis (capture 1/13) ==")
atoms = default_atoms("linear", sigma=F(1, 4))
for n in (4, 6, 8):
    row(f"n={n}", exact_moments(atoms, ridge_M(atoms), PHI["square"], n))

print("\n== 4. Noise sigma sweep, square, n=6 exact (naive own-noise trap) ==")
for basis in ("linear", "quad"):
    for sigma in (F(1, 8), F(1, 4), F(1, 2), F(1)):
        atoms = default_atoms(basis, sigma=sigma)
        row(f"{basis} sigma={sigma}",
            exact_moments(atoms, ridge_M(atoms), PHI["square"], 6))

print("\n== 5. Pilot-error scale: bias orders (analytic, quad basis) ==")
for scale in (F(1), F(1, 2), F(1, 4), F(1, 8)):
    atoms = default_atoms("quad", a=F(1, 4) * scale, b=F(1, 8) * scale)
    M = ridge_M(atoms)
    for name in ("square", "cubic", "quartic"):
        an = analytic_expectations(atoms, M, PHI[name])
        th = theta0(atoms, PHI[name])
        print(f"scale={str(scale):4s} {name:8s} " + " ".join(
            f"{k}={float(an[k] - th):+.6f}" for k in ("dml", "u2", "u3")))

print("\n== 6. Ridge eta on M: capture / exact n=6 square, quad basis ==")
atoms = default_atoms("quad", sigma=F(1, 4))
for eta in (F(0), F(1, 500), F(1, 100), F(1, 20), F(1, 5), F(1)):
    M = ridge_M(atoms, eta)
    ex = exact_moments(atoms, M, PHI["square"], 6)
    print(f"eta={str(eta):6s} capture={float(capture_ratio(atoms, M)):.4f} "
          f"u3 bias={float(ex['u3']['bias']):+.5f} rmse={rmse(ex, 'u3'):.4f} "
          f"dml rmse={rmse(ex, 'dml'):.4f}")

print("\n== 7. Jackknife calibration exact: E[Vjack]/Var(U3), 95% coverage ==")
for name in ("square", "cubic", "quartic"):
    atoms = default_atoms("quad", sigma=F(1, 4))
    for n in (4, 6, 8):
        ex = exact_moments(atoms, ridge_M(atoms), PHI[name], n)
        print(f"{name:8s} n={n:2d} ratio="
              f"{float(ex['jack_E_var'] / ex['u3']['var']):.3f} "
              f"coverage={float(ex['jack_coverage']):.3f} "
              f"u3bias={float(ex['u3']['bias']):+.4f}")

print("\n== 8. Sensitivity interval (convex square, linear basis, n=8) ==")
atoms = default_atoms("linear", sigma=F(1, 4))
for budget in (0.0, 0.03, 0.06, 0.09, 0.125, 0.2):
    ex = exact_moments(atoms, ridge_M(atoms), PHI["square"], 8,
                       sens_budget=budget)
    print(f"budget={budget:.3f} plain={float(ex['jack_coverage']):.3f} "
          f"sens={float(ex['sens_coverage']):.3f} "
          f"(true |u3 bias|={abs(float(ex['u3']['bias'])):.4f})")

print("\n== 9. Entropy exact n=6: clip level and Jensen on/off (linear) ==")
atoms = entropy_atoms("linear")
for clip in ((0.001, 0.999), (0.02, 0.98), (0.1, 0.9), (0.25, 0.75)):
    ex = exact_moments(atoms, ridge_M(atoms), PHI["entropy"], 6, clip=clip)
    row(f"clip={clip}", ex, ["plugin", "dml", "u2", "u3", "jloo",
                              "loo_plugin"])
ex = exact_moments(atoms, ridge_M(atoms), PHI["entropy"], 6,
                   clip=(0.02, 0.98), jensen=False)
row("jensen OFF clip=.02", ex, ["dml", "u3", "jloo", "loo_plugin"])

print("\n== 10. Entropy MC (float): JLOO small-n disaster -> large-n tie ==")
for basis in ("linear", "quad"):
    atoms = entropy_atoms(basis)
    for n in (20, 100, 500):
        r = mc_moments(atoms, ridge_M(atoms), PHI["entropy"], n, reps=200,
                       seed=3, clip=(0.02, 0.98))
        print(f"{basis:7s} n={n:3d} " + " ".join(
            f"{k}={r[k]['bias']:+.4f}/{r[k]['rmse']:.4f}"
            for k in ("plugin", "dml", "u3", "jloo", "loo_plugin")))

print("\n== 11. Square MC crossover n (quad, sigma=1/2): variance price ==")
atoms = default_atoms("quad", sigma=F(1, 2))
for n in (10, 25, 50, 100, 200, 400):
    r = mc_moments(atoms, ridge_M(atoms), PHI["square"], n, reps=300, seed=3)
    print(f"n={n:3d} " + " ".join(
        f"{k}={r[k]['bias']:+.4f}/{r[k]['rmse']:.4f}"
        for k in ("plugin", "dml", "u2", "u3", "naive")))

print("\n== 12. Cross-fitting exact: two folds 5+5 (different pilots) ==")
a1 = default_atoms("quad", sigma=F(1, 4))
a2 = default_atoms("quad", a=F(1, 8), b=F(1, 16), sigma=F(1, 4))
out = crossfit_exact([a1, a2], [ridge_M(a1), ridge_M(a2)], PHI["square"],
                     [5, 5])
row("crossfit 5+5", out, ["dml", "u3"])
print(f"  pooled jackknife coverage={float(out['jack_coverage']):.3f}")
row("single fold n=8 pilot1",
    exact_moments(a1, ridge_M(a1), PHI["square"], 8), ["dml", "u3"])
a1l = default_atoms("linear", sigma=F(1, 4))
a2l = default_atoms("linear", a=F(1, 8), b=F(1, 16), sigma=F(1, 4))
out = crossfit_exact([a1l, a2l], [ridge_M(a1l), ridge_M(a2l)],
                     PHI["square"], [5, 5])
row("crossfit linear 5+5", out, ["dml", "u3"])
print(f"  pooled jackknife coverage={float(out['jack_coverage']):.3f}")

print("\n== 13. Basis dimension k (6 x-types, MC n=50, square) ==")
xs = [F(i) for i in range(6)]
g0 = [F(i, 5) for i in range(6)]
rs = [F(1, 4), F(-1, 4), F(1, 8), F(-1, 8), F(1, 4), F(-1, 4)]
bases = {"const": basis_const(xs), "linear": basis_linear(xs),
         "quad": basis_quad(xs),
         "cubic": [(F(1), x, x ** 2, x ** 3) for x in xs],
         "full": basis_full(6)}
for nm, basis in bases.items():
    atoms = make_atoms(xs, [F(1, 6)] * 6, g0, rs, basis, sigma=F(1, 4))
    M = ridge_M(atoms)
    r = mc_moments(atoms, M, PHI["square"], 50, reps=200, seed=5)
    print(f"{nm:7s} k={len(basis[0])} capture="
          f"{float(capture_ratio(atoms, M)):.3f} "
          f"maxKii={float(max(leverage(atoms, M))):.2f} " + " ".join(
              f"{k}={r[k]['bias']:+.4f}/{r[k]['rmse']:.4f}"
              for k in ("dml", "u2", "u3")))

print("\n== 14. Heavy-tail leverage: raw x vs bounded x/(1+|x|) (MC n=50) ==")
xs = [F(-1), F(0), F(1), F(10)]
probs = [F(3, 10), F(2, 5), F(1, 4), F(1, 20)]
g0 = [F(0), F(1, 2), F(1), F(1)]
rs = [F(1, 8), F(-1, 4), F(1, 8), F(3, 8)]
for nm, basis in (("raw", basis_linear(xs)),
                  ("bounded", [(F(1), x / (1 + abs(x))) for x in xs]),
                  ("const", basis_const(xs))):
    atoms = make_atoms(xs, probs, g0, rs, basis, sigma=F(1, 4))
    M = ridge_M(atoms)
    r = mc_moments(atoms, M, PHI["square"], 50, reps=200, seed=5)
    print(f"{nm:8s} capture={float(capture_ratio(atoms, M)):.3f} "
          f"lev={[round(float(v), 2) for v in leverage(atoms, M)]} " +
          " ".join(f"{k}={r[k]['bias']:+.4f}/{r[k]['rmse']:.4f}"
                   for k in ("dml", "u3", "jloo")))

print("\n== 15. JLOO vs U3 by functional, exact n=6, quad, sigma=1/4 ==")
atoms = default_atoms("quad", sigma=F(1, 4))
for name in ("square", "neg_square", "cubic", "quartic", "reciprocal"):
    row(name, exact_moments(atoms, ridge_M(atoms), PHI[name], 6),
        ["plugin", "dml", "u2", "u3", "jloo", "loo_plugin"])
