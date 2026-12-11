from functools import cache
from hint_solver import PyBP
from .solver import Solver
from .bp import solve_bp, prior_to_ls
from preprocessors.info_gain_filter import filter_dists
from util import vprint


class BPCILWESolver(Solver):
    def __init__(self, filter, max_iter, key, key_prior, error_abs, tau, eta, quiet=False, threads=4):
        super().__init__("BP-CILWE", key, quiet)

        if error_abs != 2 * eta * tau:
            raise ValueError(f"error_abs must match the CILWE sampler's error bound: expected 2 * eta * tau, got {error_abs}")
        self.max_iter = max_iter
        self.key_prior = key_prior
        self.filter = filter
        self.error_abs = error_abs
        self.tau = tau
        self.eta = eta
        self.max_cs2 = eta * tau
        self.threads = threads

    def add_relations(self, a, z, p):
        if isinstance(p, float):
            p = [p for _ in range(len(a))]
        super().add_relations(list(zip(a, z, p)))

    def construct(self):
        prior_ls = prior_to_ls(self.key_prior)

        rhss = []
        a = []
        for ai, zi, pi in self.data:
            rhs = construct_rhs_sample(zi, self.tau, self.max_cs2, pi)
            if rhs is not None:
                rhss.append(rhs)
                a.append(ai)
        len_a_before = len(a)

        if self.filter is not None:
            vprint(self.quiet,"Filtering..")
            a, rhss = filter_dists(a, rhss, self.key_prior, self.filter)
            vprint(self.quiet,f"Kept {len(a)}/{len_a_before} relations.")
        vprint(self.quiet,f"Running with {len(a)}/{len_a_before} samples")
        if len(a) == 0:
            vprint(self.quiet,
                "All samples cannot give any information. Constructing them anyway to avoid a crash."
            )
            rhss = []
            a = []
            for ai, zi, pi in self.data:
                rhs = construct_rhs_sample(
                    zi, self.tau, self.max_cs2, pi, always_construct=True
                )
                if rhs is not None:
                    rhss.append(rhs)
                    a.append(ai)
        bp = PyBP(a, rhss, prior=prior_ls)
        if self.threads is not None:
            bp.set_nthreads(self.threads)

        def solver(k):
            guess = solve_bp(bp, self.max_iter, k, quiet=self.quiet)
            self.iterations = bp.get_niter()
            return guess

        super().construct(solver)


@cache
def construct_rhs_sample(zi, filterthresh, max_cs, p_err, always_construct=False):
    # z is pure noise (Uniform[-tau, tau]) when p_err == 1 -> no information.
    if p_err >= 1 and not always_construct:
        return None

    p_v_error = p_err / (2 * filterthresh + 1)
    p_v_tail = 1 / (2 * filterthresh + 1)  # only reachable via error branch

    rhs = []
    for vi in range(-max_cs, max_cs + 1):
        if abs(vi) <= filterthresh:
            w = p_v_error
            if vi == zi:
                w += 1 - p_err
        else:
            w = p_v_tail
        rhs.append((vi, w))
    return rhs
