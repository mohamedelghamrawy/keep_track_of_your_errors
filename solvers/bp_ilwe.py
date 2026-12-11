import scipy
from hint_solver import PyBP
from .solver import Solver
from util import vprint
from dist_types import DistType
from samplers.distributions import get_discrete_gaussian
from .bp import prior_to_ls, solve_bp
from preprocessors.info_gain_filter import filter_dists


class BPILWESolver(Solver):
    def __init__(
        self,
        key,
        filter,
        max_iter,
        key_prior,
        dist_a,
        dist_e,
        tau,
        length=256,
        quiet=False,
        threads=4,
    ):
        super().__init__("BP-ILWE", key, quiet)
        self.max_iter = max_iter
        self.key_prior = key_prior
        self.dist_a = dist_a
        self.dist_e = dist_e
        self.tau = tau
        self.length = length
        self.filter = filter
        self.threads = threads

    def add_relations(self, a, z):
        super().add_relations(list(zip(a, z)))

    def construct(self):
        prior_ls = prior_to_ls(self.key_prior)

        eta_error = self.dist_e[1]
        max_error = None
        max_key = max(abs(k) for k in self.key_prior)
        dist_error_dict = None
        if self.dist_e[0] is DistType.BINOMIAL:
            dist_error_dict = {
                k: scipy.stats.binom.pmf(k, 2 * eta_error, 0.5, loc=-eta_error)
                for k in range(-eta_error, eta_error + 1)
            }
            assert sum(dist_error_dict[k] for k in dist_error_dict) - 1.0 < 0.001
            max_error = eta_error
        elif self.dist_e[0] is DistType.DGAUSSIAN:
            dist_error_dict, max_error = get_discrete_gaussian(eta_error)
        else:
            assert self.dist_e[0] is DistType.UNIFORM
            max_error = eta_error
        rhss = []
        a = []
        for ai, zi in self.data:
            rhs = construct_rhs_sample(
                ai, zi, self.dist_e[0], dist_error_dict, max_error, max_key
            )
            if rhs is not None:
                rhss.append(rhs)
                a.append(ai)
        if self.filter is not None:
            before = len(a)
            vprint(self.quiet,"Filtering..")
            a, rhss = filter_dists(a, rhss, self.key_prior, self.filter)
            vprint(self.quiet,f"Kept {len(a)}/{before} samples.")
        vprint(self.quiet,f"Constructed {len(rhss)} distributions from {len(self.data)} relations")
        bp = PyBP(a, rhss, prior=prior_ls)
        if self.threads is not None:
            bp.set_nthreads(self.threads)

        def solver(k):
            guess = solve_bp(bp, self.max_iter, k, quiet=self.quiet)
            self.iterations = bp.get_niter()
            return guess

        super().construct(solver)


def construct_rhs_sample(a, z, dist_error, dist_error_dict, max_error, max_key):
    max_as = sum(abs(ai) * max_key for ai in a)
    min_range = max(z - max_error, -max_as)
    max_range = min(z + max_error, max_as)
    len_range = max_range - min_range + 1

    if dist_error in (DistType.BINOMIAL, DistType.DGAUSSIAN):
        rhs = [(v, dist_error_dict[z - v]) for v in range(min_range, max_range + 1)]
    elif dist_error is DistType.UNIFORM:
        if min_range == -max_as and max_range == max_as:
            return None
        p = 1 / len_range
        rhs = [(v, p) for v in range(min_range, max_range + 1)]
    else:
        raise NotImplementedError

    assert all(abs(v) <= max_as for v, _ in rhs)
    return rhs
