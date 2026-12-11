import time
import numpy as np
import sklearn.linear_model
from tqdm import tqdm
from util import compare_guess, effective_concealment_rate
from .solver import Solver
from util import vprint


class CauchyRegSolver(Solver):
    def __init__(self, key, tau, eta, quiet=False):
        self.key = key
        self.tau = tau
        self.eta = eta
        super().__init__("CauchyReg", key, quiet)

    def add_relations(self, a, z, p):
        super().add_relations(list(zip(a, z)))

    def construct(self):
        def solver(k):
            return solve_cauchy(self.data, k, self.tau, extra_filter= self.eta, quiet=self.quiet)

        super().construct(solver)


def solve_cauchy(ilwe, s, tau, extra_filter = None, quiet=False):
    '''changed behaviour. Extrafilter should be set to eta. If it is none, no extra filtering is applied.'''
    if extra_filter is not None: # Keep extra_filter for Cauchy
        extra_filter = 2 * np.sqrt(extra_filter*(extra_filter+1) / 3 * tau)
        ilwe_filtered = [(ai, bi) for ai, bi in ilwe if abs(bi) <= extra_filter]
    else:
        ilwe_filtered = ilwe

    if len(ilwe_filtered) == 0:
        vprint(quiet,"No samples survived the filter. Running with everything we have.")
    else:
        vprint(quiet,f"Running with {len(ilwe_filtered)} out of {len(ilwe)} samples")
        ilwe = ilwe_filtered

    concealment_rate, concealed = effective_concealment_rate(ilwe, s)
    vprint(quiet, f"Effective concealment rate after extra_filter: {concealment_rate:.6f} ({concealed}/{len(ilwe)})")

    a, b = zip(*ilwe)
    TIMEOUT = 120
    lr = sklearn.linear_model.LinearRegression(n_jobs=1, fit_intercept=False)
    convergence_counter = 0
    start = time.time()
    n = len(b)
    beta = s

    weights = np.ones(n) / n

    last_estimate = np.zeros_like(beta)
    iterations = 1 << 32  # limit is given via convergence and timeout
    convergence_eps = 0.01
    convergence_min_run = 10
    distance = 1e32

    if not quiet:
        pbar = tqdm(range(iterations), dynamic_ncols=True)
    else:
        pbar = range(iterations)

    for _ in pbar:
        # Fit Least Squares (weighted)
        lr.fit(a, b, sample_weight=weights)
        beta_est = lr.coef_

        # Calculate the number of correct predictions (round beta_est to integer)
        guess = np.round(beta_est).astype(int)
        distance, correct = compare_guess(beta, guess)

        if not quiet:
            pbar.set_description(
                f"Correct: {correct}; Distance: {distance}"
            )

        # Calculate the residuals
        residuals = b - a @ beta_est

        weights = 1 / (1 + residuals**2)
        weights /= np.sum(weights)

        # assume it converged if max norm of last estimate - current estimate < eps
        converged = np.max(np.abs(beta_est - last_estimate)) < convergence_eps
        last_estimate = beta_est
        if converged:
            convergence_counter += 1
        else:
            convergence_counter = 0

        if correct == 256 or convergence_counter >= convergence_min_run:
            break
        if time.time() - start >= TIMEOUT:
            break
    guess = np.round(beta_est).astype(int)
    if not quiet:
        pbar.close()
    return guess
