"""
ensemble.py — Nelder-Mead ensemble weight optimization (notebook version).

Extracted from the main notebook for standalone reuse.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score


def optimize_ensemble_weights(
    oof_preds: dict,
    model_names: list,
    y_true: np.ndarray,
    n_restarts: int = 5,
    maxiter: int = 5000,
) -> tuple:
    """
    Find optimal blend weights via Nelder-Mead minimization.

    The objective function is: minimize -accuracy(y, weighted_average(OOF_probs)).
    Multiple starting points guard against local optima.

    Args:
        oof_preds:    Dict {model_name: (N, n_classes) array}.
        model_names:  Ordered list of keys in oof_preds.
        y_true:       Integer-encoded ground-truth labels.
        n_restarts:   Number of Nelder-Mead runs.
        maxiter:      Max iterations per run.

    Returns:
        weights:   Normalised blend weights, shape (n_models,).
        best_acc:  OOF accuracy with optimal weights.
    """
    n = len(model_names)

    def objective(w):
        w = np.abs(w) / (np.abs(w).sum() + 1e-10)
        combined = sum(w[i] * oof_preds[name] for i, name in enumerate(model_names))
        return -accuracy_score(y_true, combined.argmax(axis=1))

    best_result, best_score = None, 1.0
    rng = np.random.default_rng(42)

    # First restart: uniform weights
    init_points = [np.ones(n) / n]
    # Remaining: random Dirichlet samples
    for _ in range(n_restarts - 1):
        init_points.append(rng.dirichlet(np.ones(n) * 0.5))

    for w0 in init_points:
        result = minimize(objective, w0, method='Nelder-Mead',
                         options={'maxiter': maxiter, 'xatol': 1e-6, 'fatol': 1e-8})
        if result.fun < best_score:
            best_score  = result.fun
            best_result = result

    weights  = np.abs(best_result.x)
    weights /= weights.sum()
    return weights, -best_score


def apply_weights(oof_preds: dict, model_names: list, weights: np.ndarray) -> np.ndarray:
    """Return weighted average of OOF/test prediction arrays."""
    combined = np.zeros_like(oof_preds[model_names[0]])
    for w, name in zip(weights, model_names):
        combined += w * oof_preds[name]
    return combined
