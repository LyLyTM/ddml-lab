import unittest
from fractions import Fraction as F

from ddml_lab.core import (PHI, Tr_values, analytic_expectations,
                           basis_const, basis_full, basis_linear, basis_quad,
                           capture_ratio, default_atoms, entropy_atoms,
                           estimators, exact_moments, gram,
                           jackknife_u3_alg1, jackknife_u3_brute, make_atoms,
                           mat_inv, ridge_M, theta0, u3_naive_triple)
from ddml_lab.extra import crossfit_exact, leverage, mc_moments

SAMPLE = [(0, F(1, 2)), (1, F(0)), (2, F(3, 2)), (1, F(1)), (0, F(-1, 2))]


class TestAlgebra(unittest.TestCase):
    def test_mat_inv(self):
        A = [[F(2), F(1)], [F(1), F(3)]]
        inv = mat_inv(A)
        self.assertEqual(inv, [[F(3, 5), F(-1, 5)], [F(-1, 5), F(2, 5)]])

    def test_capture_const_zero(self):
        # E[r]=0 in default scenario, so constant space reproduces nothing
        atoms = default_atoms("const")
        self.assertEqual(capture_ratio(atoms, ridge_M(atoms)), 0)
        self.assertEqual(Tr_values(atoms, ridge_M(atoms)), [F(0)] * 3)

    def test_capture_linear(self):
        atoms = default_atoms("linear")
        self.assertEqual(capture_ratio(atoms, ridge_M(atoms)), F(1, 13))

    def test_capture_quad_full(self):
        for name in ("quad", "full"):
            atoms = default_atoms(name)
            self.assertEqual(capture_ratio(atoms, ridge_M(atoms)), 1)
            self.assertEqual(Tr_values(atoms, ridge_M(atoms)),
                             [a["r"] for a in atoms])

    def test_ridge_shrinks_capture(self):
        atoms = default_atoms("quad")
        caps = [capture_ratio(atoms, ridge_M(atoms, eta))
                for eta in (F(0), F(1, 100), F(1, 10), F(1))]
        self.assertTrue(all(caps[i] > caps[i + 1] for i in range(3)))

    def test_factored_u3_equals_triple_definition(self):
        for basis in ("const", "linear", "quad"):
            atoms = default_atoms(basis)
            M = ridge_M(atoms)
            for name in ("square", "cubic", "quartic", "reciprocal"):
                self.assertEqual(
                    estimators(SAMPLE, atoms, M, PHI[name])["u3"],
                    u3_naive_triple(SAMPLE, atoms, M, PHI[name]))

    def test_jackknife_alg1_equals_brute(self):
        atoms = default_atoms("quad")
        M = ridge_M(atoms)
        for name in ("square", "cubic", "quartic"):
            va, loa = jackknife_u3_alg1(SAMPLE, atoms, M, PHI[name])
            vb, lob = jackknife_u3_brute(SAMPLE, atoms, M, PHI[name])
            self.assertEqual(va, vb)
            self.assertEqual(loa, lob)

    def test_jloo_equals_u3_for_square(self):
        # quadratic functional: JLOO and U3 coincide sample by sample
        for basis in ("const", "linear", "quad"):
            atoms = default_atoms(basis)
            est = estimators(SAMPLE, atoms, ridge_M(atoms), PHI["square"])
            self.assertEqual(est["jloo"], est["u3"])

    def test_n_too_small(self):
        atoms = default_atoms("linear")
        with self.assertRaises(ValueError):
            estimators(SAMPLE[:2], atoms, ridge_M(atoms), PHI["square"])
        with self.assertRaises(ValueError):
            jackknife_u3_alg1(SAMPLE[:3], atoms, ridge_M(atoms),
                              PHI["square"])


class TestExactBias(unittest.TestCase):
    def test_analytic_equals_enumeration(self):
        for basis in ("const", "linear", "quad"):
            atoms = default_atoms(basis)
            M = ridge_M(atoms)
            for name in ("square", "cubic", "quartic", "reciprocal",
                         "neg_square"):
                ex = exact_moments(atoms, M, PHI[name], 5)
                an = analytic_expectations(atoms, M, PHI[name])
                for k in an:
                    self.assertEqual(ex[k]["mean"], an[k], (basis, name, k))

    def test_dml_bias_square_is_minus_Er2(self):
        atoms = default_atoms("linear")
        ex = exact_moments(atoms, ridge_M(atoms), PHI["square"], 4)
        er2 = sum(a["p"] * a["r"] ** 2 for a in atoms)
        self.assertEqual(ex["dml"]["bias"], -er2)

    def test_u3_unbiased_square_cubic_when_Tr_equals_r(self):
        atoms = default_atoms("quad")
        for name in ("square", "cubic"):
            ex = exact_moments(atoms, ridge_M(atoms), PHI[name], 5)
            self.assertEqual(ex["u3"]["bias"], 0)
            self.assertEqual(ex["jloo"]["bias"] if name == "square" else 0, 0)

    def test_u2_cubic_bias_remains_when_Tr_equals_r(self):
        atoms = default_atoms("quad")
        ex = exact_moments(atoms, ridge_M(atoms), PHI["cubic"], 5)
        self.assertNotEqual(ex["u2"]["bias"], 0)
        self.assertEqual(ex["u3"]["bias"], 0)

    def test_quartic_u3_bias_is_fourth_order(self):
        atoms = default_atoms("quad")
        ex = exact_moments(atoms, ridge_M(atoms), PHI["quartic"], 5)
        # -E[r^4] from the uncancelled quartic Taylor term
        self.assertEqual(ex["u3"]["bias"],
                         -sum(a["p"] * a["r"] ** 4 for a in atoms))

    def test_u3_bias_sign_known_convex_concave(self):
        atoms = default_atoms("linear")  # partial capture
        ex = exact_moments(atoms, ridge_M(atoms), PHI["square"], 5)
        self.assertLess(ex["u3"]["bias"], 0)
        ex2 = exact_moments(atoms, ridge_M(atoms), PHI["neg_square"], 5)
        self.assertGreater(ex2["u3"]["bias"], 0)
        self.assertEqual(ex["u3"]["bias"], -ex2["u3"]["bias"])

    def test_u3_bias_formula_partial_capture(self):
        atoms = default_atoms("linear")
        M = ridge_M(atoms)
        tr = Tr_values(atoms, M)
        expect = -sum(a["p"] * (a["r"] - t) ** 2
                      for a, t in zip(atoms, tr))
        ex = exact_moments(atoms, M, PHI["square"], 5)
        self.assertEqual(ex["u3"]["bias"], expect)

    def test_naive_own_noise_bias(self):
        # naive - dml expectation = E[Var(Y|X)] for phi=t^2 (phi''/2=1)
        # plus E[r^2] which exactly cancels the DML bias
        for sigma in (F(1, 8), F(1, 2), F(1)):
            atoms = default_atoms("linear", sigma=sigma)
            ex = exact_moments(atoms, ridge_M(atoms), PHI["square"], 4)
            self.assertEqual(ex["naive"]["bias"], sigma ** 2)

    def test_const_space_no_debiasing(self):
        atoms = default_atoms("const")
        ex = exact_moments(atoms, ridge_M(atoms), PHI["square"], 5)
        self.assertEqual(ex["u2"]["bias"], ex["dml"]["bias"])
        self.assertEqual(ex["u3"]["bias"], ex["dml"]["bias"])
        self.assertGreater(ex["u3"]["var"], ex["dml"]["var"])

    def test_plugin_bias_can_beat_dml(self):
        atoms = default_atoms("linear")
        ex = exact_moments(atoms, ridge_M(atoms), PHI["square"], 5)
        self.assertLess(abs(ex["plugin"]["bias"]), abs(ex["dml"]["bias"]))

    def test_jackknife_overestimates_at_tiny_n(self):
        atoms = default_atoms("quad", sigma=F(1, 4))
        ex = exact_moments(atoms, ridge_M(atoms), PHI["quartic"], 8)
        self.assertGreater(ex["jack_E_var"], ex["u3"]["var"])
        self.assertLess(float(ex["jack_coverage"]), 0.99)

    def test_sensitivity_widening_helps_coverage(self):
        atoms = default_atoms("linear", sigma=F(1, 4))
        M = ridge_M(atoms)
        ex = exact_moments(atoms, M, PHI["square"], 8, sens_budget=0.13)
        self.assertGreaterEqual(ex["sens_coverage"], ex["jack_coverage"])


class TestEntropyAndExtra(unittest.TestCase):
    def test_entropy_dml_overestimates(self):
        atoms = entropy_atoms("linear")
        ex = exact_moments(atoms, ridge_M(atoms), PHI["entropy"], 6,
                           clip=(0.02, 0.98))
        self.assertGreater(float(ex["dml"]["bias"]), 0.1)
        self.assertLess(abs(float(ex["u3"]["bias"])),
                        abs(float(ex["dml"]["bias"])))

    def test_entropy_jloo_needs_clip_at_tiny_n(self):
        atoms = entropy_atoms("quad")
        with self.assertRaises((ValueError, ZeroDivisionError)):
            exact_moments(atoms, ridge_M(atoms), PHI["entropy"], 6)

    def test_crossfit_two_folds(self):
        a1 = default_atoms("quad", sigma=F(1, 4))
        a2 = default_atoms("quad", a=F(1, 8), b=F(1, 16), sigma=F(1, 4))
        out = crossfit_exact([a1, a2], [ridge_M(a1), ridge_M(a2)],
                             PHI["square"], [5, 5])
        self.assertEqual(out["u3"]["bias"], 0)
        self.assertLess(out["dml"]["bias"], 0)
        self.assertLess(out["u3"]["mse"], out["dml"]["mse"])

    def test_leverage_full_basis(self):
        atoms = default_atoms("full")
        lev = leverage(atoms, ridge_M(atoms))
        self.assertEqual(lev, [F(3)] * 3)  # 1/p_x for indicator basis

    def test_mc_matches_exact_bias(self):
        atoms = default_atoms("quad", sigma=F(1, 4))
        M = ridge_M(atoms)
        ex = exact_moments(atoms, M, PHI["square"], 10)
        mc = mc_moments(atoms, M, PHI["square"], 10, reps=600, seed=11)
        self.assertAlmostEqual(mc["u3"]["bias"], float(ex["u3"]["bias"]),
                               delta=0.03)
        self.assertAlmostEqual(mc["dml"]["bias"], float(ex["dml"]["bias"]),
                               delta=0.03)

    def test_theta0_square(self):
        atoms = default_atoms("linear")
        self.assertEqual(theta0(atoms, PHI["square"]), F(5, 12))


if __name__ == "__main__":
    unittest.main()
