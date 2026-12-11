from pathlib import Path
import numpy as np


DILITHIUM_N = 256
DILITHIUM_K = 4
DILITHIUM_Q = 8380417
DILITHIUM_BETA = 78
DILITHIUM_GAMMA_2 = (DILITHIUM_Q - 1) // 88

PROJECT_DIR = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_DIR / "results"


def first_success(run, solver, target=DILITHIUM_N * DILITHIUM_K, default=float("nan")):
    for samples, correct in run.get(solver, {}).get("correct", []):
        if correct == target:
            return samples
    return default


def signature_count_at(run, relations, default=float("nan")):
    return dict(run.get("signature_count", [])).get(relations, default)


def _average_recovery_curve(runs, solver, target):
    relations = sorted({m for run in runs for m, _ in run[solver]["correct"]})
    curves = []
    for run in runs:
        points = dict(run[solver]["correct"])
        success_m = first_success(run, solver, target=target, default=None)
        curves.append([
            points.get(m, target if success_m is not None and m > success_m else np.nan)
            for m in relations
        ])

    recovery_curve = []
    for m, correct in zip(relations, np.mean(curves, axis=0)):
        recovery_curve.append((m, float(correct)))
        if correct == target:
            break
    return recovery_curve
