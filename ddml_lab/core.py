"""Exact finite-population laboratory for deep debiased ML (DDML).

Direct functionals theta0 = E[phi(g0(X))] only (no counterfactual arm /
propensity chain term).  The pilot ghat and the working-space matrix M are
conditioned on (as if fitted on a separate training fold), exactly as in
Section 2 of Chernozhukov & Shi, arXiv:2612.28545.  Everything is Fraction
arithmetic for polynomial/rational phi, so bias/variance/MSE/coverage over
all evaluation-fold samples are exact, not simulated.
"""
from fractions import Fraction
from itertools import combinations_with_replacement
from math import factorial, log, sqrt

F = Fraction


# ---------------------------------------------------------------- matrices
def mat_inv(A):
    n = len(A)
    aug = [list(A[i]) + [F(1) if i == j else F(0) for j in range(n)]
           for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if piv is None:
            raise ValueError("singular matrix")
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [v / d for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [v - f * w for v, w in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def gram(atoms):
    k = len(atoms[0]["b"])
    return [[sum(a["p"] * a["b"][i] * a["b"][j] for a in atoms)
             for j in range(k)] for i in range(k)]


def ridge_M(atoms, eta=F(0)):
    G = gram(atoms)
    k = len(G)
    return mat_inv([[G[i][j] + (eta if i == j else F(0))
                     for j in range(k)] for i in range(k)])


def kernel(b1, M, b2):
    return sum(b1[i] * M[i][j] * b2[j]
               for i in range(len(b1)) for j in range(len(b2)))


# ------------------------------------------------------------------- atoms
def make_atoms(xs, probs, g0s, rs, basis, sigma=None, bernoulli=False):
    """basis: list of basis rows, one per x type.  r = g0 - ghat."""
    atoms = []
    for x, p, g0, r, b in zip(xs, probs, g0s, rs, basis):
        if bernoulli:
            ys = [(F(1), g0), (F(0), 1 - g0)]
        else:
            ys = [(g0 + sigma, F(1, 2)), (g0 - sigma, F(1, 2))]
        atoms.append({"x": x, "p": F(p), "g0": F(g0), "r": F(r),
                      "ghat": F(g0) - F(r), "b": tuple(F(v) for v in b),
                      "ys": ys})
    assert sum(a["p"] for a in atoms) == 1
    return atoms


def basis_const(xs):
    return [(F(1),) for _ in xs]


def basis_linear(xs):
    return [(F(1), F(x)) for x in xs]


def basis_quad(xs):
    return [(F(1), F(x), F(x) ** 2) for x in xs]


def basis_full(n):
    return [tuple(F(1) if i == j else F(0) for j in range(n))
            for i in range(n)]


def theta0(atoms, phi):
    return sum(a["p"] * phi[0](a["g0"]) for a in atoms)


def Tr_values(atoms, M):
    """(Tr)(x) = E[K(x,X) r(X)] for each atom type."""
    return [sum(c["p"] * kernel(a["b"], M, c["b"]) * c["r"] for c in atoms)
            for a in atoms]


def capture_ratio(atoms, M):
    """E[(Tr)^2] / E[r^2]: fraction of pilot-error energy reproduced."""
    tr = Tr_values(atoms, M)
    num = sum(a["p"] * t * t for a, t in zip(atoms, tr))
    den = sum(a["p"] * a["r"] ** 2 for a in atoms)
    return num / den if den else F(1)


# --------------------------------------------------------------------- phi
# phi = (phi, phi', phi'', phi''')
PHI = {
    "square": (lambda t: t * t, lambda t: 2 * t,
               lambda t: F(2), lambda t: F(0)),
    "neg_square": (lambda t: -t * t, lambda t: -2 * t,
                   lambda t: F(-2), lambda t: F(0)),
    "cubic": (lambda t: t ** 3, lambda t: 3 * t * t,
              lambda t: 6 * t, lambda t: F(6)),
    "quartic": (lambda t: t ** 4, lambda t: 4 * t ** 3,
                lambda t: 12 * t * t, lambda t: 24 * t),
    "reciprocal": (lambda t: 1 / (3 - t), lambda t: 1 / (3 - t) ** 2,
                   lambda t: 2 / (3 - t) ** 3, lambda t: 6 / (3 - t) ** 4),
}


def _ent(t):
    t = float(t)
    return -(t * log(t) + (1 - t) * log(1 - t))


PHI["entropy"] = (
    _ent,
    lambda t: log((1 - float(t)) / float(t)),
    lambda t: -1.0 / (float(t) * (1 - float(t))),
    lambda t: (1 - 2 * float(t)) / (float(t) ** 2 * (1 - float(t)) ** 2),
)


# --------------------------------------------------------------- estimators
def _leaf(sample, atoms, M):
    """Algorithm 1 factored summaries A_i, Q_i, J_i and per-obs fields."""
    n = len(sample)
    obs = []
    mb_cache = {}
    for ai, y in sample:
        a = atoms[ai]
        eps = y - a["ghat"]
        if ai not in mb_cache:
            mb_cache[ai] = tuple(
                sum(M[i][j] * a["b"][j] for j in range(len(a["b"])))
                for i in range(len(a["b"])))
        u = tuple(eps * v for v in mb_cache[ai])
        obs.append({"a": a, "y": y, "eps": eps, "u": u,
                    "delta": sum(a["b"][i] * u[i] for i in range(len(u)))})
    k = len(atoms[0]["b"])
    S1 = [sum(o["u"][i] for o in obs) for i in range(k)]
    S2 = [[sum(o["u"][i] * o["u"][j] for o in obs) for j in range(k)]
          for i in range(k)]
    for o in obs:
        b = o["a"]["b"]
        o["A"] = sum(b[i] * S1[i] for i in range(k)) - o["delta"]
        o["Q"] = sum(b[i] * S2[i][j] * b[j]
                     for i in range(k) for j in range(k)) - o["delta"] ** 2
        o["J"] = o["A"] ** 2 - o["Q"]
    return obs


def estimators(sample, atoms, M, phi, clip=None, jensen=True):
    """All direct-functional estimators on one evaluation fold (Alg. 1-2)."""
    n = len(sample)
    if n < 3:
        raise ValueError("need n>=3 for U3")
    obs = _leaf(sample, atoms, M)
    s1, h, w = [], [], []
    phi_cache = {}
    for o in obs:
        g, e = o["a"]["ghat"], o["eps"]
        if g not in phi_cache:
            phi_cache[g] = tuple(f(g) for f in phi)
        p0, p1, p2, p3 = phi_cache[g]
        s1.append(p0 + p1 * e)
        h.append(p2 * e)
        w.append(-p2 / 2 + p3 * e / 6)
    G1 = sum(s1)
    G2 = sum(hi * o["A"] for hi, o in zip(h, obs))
    G3 = sum(wi * o["J"] for wi, o in zip(w, obs))
    dml = G1 / n
    out = {
        "plugin": sum(phi[0](o["a"]["ghat"]) for o in obs) / n,
        "dml": dml,
        "u2": dml + G2 / (2 * n * (n - 1)),
        "u3": dml + G2 / (n * (n - 1)) + G3 / (n * (n - 1) * (n - 2)),
        # naive own-noise quadratic correction (the trap of Sec. 2.1)
        "naive": dml + sum(phi[2](o["a"]["ghat"]) * o["eps"] ** 2
                           for o in obs) / (2 * n),
    }
    # DDML-JLOO (Algorithm 2, direct: alpha=1 so curvature coeff 1/2)
    m = n - 1
    tot = 0
    for o in obs:
        g_loo = o["a"]["ghat"] + o["A"] / m
        v = max(o["Q"] - o["A"] ** 2 / m, 0) / (m * (m - 1))
        g_eval = g_loo
        if clip is not None:
            g_eval = min(max(g_loo, clip[0]), clip[1])
        score = phi[0](g_eval) + phi[1](g_eval) * (o["y"] - g_eval)
        if jensen:
            score = score + phi[2](g_eval) * v / 2
        tot = tot + score
    out["jloo"] = tot / n
    # LOO plug-in only (no first-order score, no Jensen)
    tot = 0
    for o in obs:
        g_loo = o["a"]["ghat"] + o["A"] / m
        if clip is not None:
            g_loo = min(max(g_loo, clip[0]), clip[1])
        tot = tot + phi[0](g_loo)
    out["loo_plugin"] = tot / n
    return out


def u3_naive_triple(sample, atoms, M, phi):
    """U3 from the literal definitions (2.2)-(2.3): O(n^3), for checking."""
    n = len(sample)
    K = [[kernel(atoms[sample[i][0]]["b"], M, atoms[sample[j][0]]["b"])
          for j in range(n)] for i in range(n)]
    eps = [y - atoms[ai]["ghat"] for ai, y in sample]
    tot = 0
    for i in range(n):
        g = atoms[sample[i][0]]["ghat"]
        rhat = sum(K[i][j] * eps[j] for j in range(n) if j != i) / (n - 1)
        rhat2 = sum(K[i][j] * K[i][l] * eps[j] * eps[l]
                    for j in range(n) for l in range(n)
                    if j != i and l != i and j != l) / ((n - 1) * (n - 2))
        tot = tot + (phi[0](g) + phi[1](g) * eps[i]
                     + phi[2](g) * eps[i] * rhat
                     - phi[2](g) / 2 * rhat2
                     + phi[3](g) * eps[i] * rhat2 / 6)
    return tot / n


def jackknife_u3_alg1(sample, atoms, M, phi):
    """Exact delete-one jackknife variance, Algorithm 1 step 4."""
    n = len(sample)
    if n < 4:
        raise ValueError("need n>=4 for jackknife")
    obs = _leaf(sample, atoms, M)
    k = len(atoms[0]["b"])
    s1, h, w = [], [], []
    phi_cache = {}
    for o in obs:
        g, e = o["a"]["ghat"], o["eps"]
        if g not in phi_cache:
            phi_cache[g] = tuple(f(g) for f in phi)
        p0, p1, p2, p3 = phi_cache[g]
        s1.append(p0 + p1 * e)
        h.append(p2 * e)
        w.append(-p2 / 2 + p3 * e / 6)
    G1 = sum(s1)
    G2 = sum(hi * o["A"] for hi, o in zip(h, obs))
    G3 = sum(wi * o["J"] for wi, o in zip(w, obs))
    vh = [sum(h[j] * obs[j]["a"]["b"][i] for j in range(n)) for i in range(k)]
    vwA = [sum(w[j] * obs[j]["A"] * obs[j]["a"]["b"][i] for j in range(n))
           for i in range(k)]
    MwBB = [[sum(w[j] * obs[j]["a"]["b"][i] * obs[j]["a"]["b"][l]
                 for j in range(n)) for l in range(k)] for i in range(k)]
    loo = []
    for i, o in enumerate(obs):
        dG2 = h[i] * o["A"] + sum(o["u"][t] * vh[t] for t in range(k)) \
            - h[i] * o["delta"]
        dG3 = (w[i] * o["J"]
               + 2 * (sum(o["u"][t] * vwA[t] for t in range(k))
                      - w[i] * o["A"] * o["delta"])
               - 2 * (sum(o["u"][t] * MwBB[t][l] * o["u"][l]
                          for t in range(k) for l in range(k))
                      - w[i] * o["delta"] ** 2))
        loo.append((G1 - s1[i]) / (n - 1)
                   + (G2 - dG2) / ((n - 1) * (n - 2))
                   + (G3 - dG3) / ((n - 1) * (n - 2) * (n - 3)))
    mean = sum(loo) / n
    var = (n - 1) / n * sum((v - mean) ** 2 for v in loo)
    return var, loo


def jackknife_u3_brute(sample, atoms, M, phi):
    n = len(sample)
    loo = [estimators(sample[:i] + sample[i + 1:], atoms, M, phi)["u3"]
           for i in range(n)]
    mean = sum(loo) / n
    return (n - 1) / n * sum((v - mean) ** 2 for v in loo), loo


# ------------------------------------------------------- analytic bias terms
def analytic_expectations(atoms, M, phi):
    """E[estimator] in closed form (conditional on pilot/M), direct case.

    plugin: E phi(ghat); dml: +E phi' r; u2: +1/2 E phi'' r Tr;
    u3: +E phi'' r Tr -1/2 E phi'' (Tr)^2 + 1/6 E phi''' r (Tr)^2;
    naive: dml + 1/2 E phi'' (r^2 + Var(Y|X)).
    """
    tr = Tr_values(atoms, M)
    base = sum(a["p"] * phi[0](a["ghat"]) for a in atoms)
    lin = sum(a["p"] * phi[1](a["ghat"]) * a["r"] for a in atoms)
    dml = base + lin
    u2 = dml + sum(a["p"] * phi[2](a["ghat"]) * a["r"] * t
                   for a, t in zip(atoms, tr)) / 2
    u3 = (dml + sum(a["p"] * phi[2](a["ghat"]) * a["r"] * t
                    for a, t in zip(atoms, tr))
          - sum(a["p"] * phi[2](a["ghat"]) * t * t
                for a, t in zip(atoms, tr)) / 2
          + sum(a["p"] * phi[3](a["ghat"]) * a["r"] * t * t
                for a, t in zip(atoms, tr)) / 6)
    naive = dml + sum(
        a["p"] * phi[2](a["ghat"]) *
        (a["r"] ** 2 + sum(py * (y - a["g0"]) ** 2 for y, py in a["ys"]))
        for a in atoms) / 2
    return {"plugin": base, "dml": dml, "u2": u2, "u3": u3, "naive": naive}


# ------------------------------------------------------------ exact moments
def obs_types(atoms):
    out = []
    for ai, a in enumerate(atoms):
        for y, py in a["ys"]:
            if py > 0:
                out.append(((ai, y), a["p"] * py))
    return out


def exact_moments(atoms, M, phi, n, clip=None, jensen=True,
                  sens_budget=None):
    """Exact mean/var/MSE of every estimator over all n-samples.

    Estimators are symmetric, so enumerate multisets with multinomial
    weights.  Also exact jackknife calibration and interval coverage.
    """
    th = theta0(atoms, phi)
    types = obs_types(atoms)
    names = None
    agg = {}
    jack_e = jack_cov = sens_cov = F(0)
    total_w = F(0)
    for combo in combinations_with_replacement(range(len(types)), n):
        counts = {}
        for c in combo:
            counts[c] = counts.get(c, 0) + 1
        w = F(factorial(n))
        for c, cnt in counts.items():
            w = w / factorial(cnt) * types[c][1] ** cnt
        sample = [types[c][0] for c in combo]
        est = estimators(sample, atoms, M, phi, clip=clip, jensen=jensen)
        if names is None:
            names = list(est)
            agg = {nm: [F(0), F(0)] for nm in names}  # E, E[(.-th)^2]
        for nm in names:
            agg[nm][0] += w * est[nm]
            agg[nm][1] += w * (est[nm] - th) ** 2
        if n >= 4:
            vj, _ = jackknife_u3_alg1(sample, atoms, M, phi)
            jack_e += w * vj
            half = 1.959964 * sqrt(float(vj)) if vj > 0 else 0.0
            if abs(float(est["u3"] - th)) <= half:
                jack_cov += w
            if sens_budget is not None:
                # convex phi'': widen upper endpoint only (App. A.2 idea)
                if float(est["u3"]) - half <= float(th) <= \
                        float(est["u3"]) + half + sens_budget:
                    sens_cov += w
        total_w += w
    assert total_w == 1, total_w
    out = {"theta": th}
    for nm in names:
        mean, mse = agg[nm]
        out[nm] = {"mean": mean, "bias": mean - th, "mse": mse,
                   "var": mse - (mean - th) ** 2}
    if n >= 4:
        out["jack_E_var"] = jack_e
        out["jack_coverage"] = jack_cov
        if sens_budget is not None:
            out["sens_coverage"] = sens_cov
    return out


# ------------------------------------------------------------- scenarios
def default_atoms(basis_name="linear", a=F(1, 4), b=F(1, 8), sigma=F(1, 2)):
    """x in {0,1,2} uniform; r = a*(1,-2,1) + b*(-1,0,1).

    Linear basis captures the b part, misses the a (quadratic) part;
    quad/full basis captures all of r.
    """
    xs = [F(0), F(1), F(2)]
    rs = [a - b, -2 * a, a + b]
    basis = {"const": basis_const(xs), "linear": basis_linear(xs),
             "quad": basis_quad(xs), "full": basis_full(3)}[basis_name]
    return make_atoms(xs, [F(1, 3)] * 3, [F(0), F(1, 2), F(1)], rs, basis,
                      sigma=sigma)


def entropy_atoms(basis_name="linear", shrink=F(1, 2)):
    """Bernoulli p0 near boundaries; pilot shrunk toward 1/2 by `shrink`."""
    xs = [F(0), F(1), F(2)]
    p0 = [F(1, 20), F(1, 2), F(19, 20)]
    ghat = [F(1, 2) + (1 - shrink) * (p - F(1, 2)) for p in p0]
    rs = [p - g for p, g in zip(p0, ghat)]
    basis = {"const": basis_const(xs), "linear": basis_linear(xs),
             "quad": basis_quad(xs), "full": basis_full(3)}[basis_name]
    return make_atoms(xs, [F(1, 3)] * 3, p0, rs, basis, bernoulli=True)
