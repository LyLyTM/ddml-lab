"""Exact laboratory for deep debiased machine learning (arXiv:2612.28545)."""
from .core import (PHI, analytic_expectations, capture_ratio, default_atoms,
                   entropy_atoms, estimators, exact_moments,
                   jackknife_u3_alg1, jackknife_u3_brute, ridge_M,
                   theta0, u3_naive_triple)
from .extra import crossfit_exact, leverage, mc_moments

__all__ = ["PHI", "analytic_expectations", "capture_ratio", "crossfit_exact",
           "default_atoms", "entropy_atoms", "estimators", "exact_moments",
           "jackknife_u3_alg1", "jackknife_u3_brute", "leverage",
           "mc_moments", "ridge_M", "theta0", "u3_naive_triple"]
__version__ = "0.1.0"
