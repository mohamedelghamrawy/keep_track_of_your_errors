from hint_solver import PyIneqBP
from .solver import Solver
from .bp import solve_bp, prior_to_ls
from preprocessors import FILTER_TYPES, InequalityInfoGain, InequalityEntropyFilter, InequalityRandomFilter
from util import vprint


class BPIneqSolver(Solver):
    def __init__(
        self, filter, max_iter, key_prior, key, tau, quiet=False, threads=4, filter_type="info_gain"):
        name = "BP-Ineq" if filter_type == "info_gain" else f"BP-Ineq-{filter_type}"
        super().__init__(name, key, quiet)
        self.max_iter = max_iter
        self.key_prior = key_prior
        self.filter = filter
        self.tau = tau
        self.max_key = max(abs(k) for k in self.key_prior)
        self.max_as = self.max_key * tau
        self.threads = threads
        self.filter_type = filter_type

    def add_relations(self, coefficients, bounds, p_corrects):
        if isinstance(p_corrects, float) or isinstance(p_corrects, int):
            vprint(self.quiet, f"{self.name}: Using global correctness of {p_corrects}")
            p_corrects = [p_corrects for _ in range(len(coefficients))]
        super().add_relations(list(zip(coefficients, bounds, p_corrects)))

    def construct(self):
        prior_ls = prior_to_ls(self.key_prior)

        if self.filter is not None:
            vprint(self.quiet, "Filtering..")
            p_corrects = (p for _, _, p in self.data)
            if self.filter_type == "info_gain":
                preprocessor = InequalityInfoGain(self.key_prior, self.tau, p_corrects)
            elif self.filter_type == "random":
                preprocessor = InequalityRandomFilter()
            else:
                preprocessor = InequalityEntropyFilter(self.key_prior, self.tau, p_corrects, self.filter_type)
            indices = preprocessor.filter(self.data, self.filter)
            data_filtered = [self.data[i] for i in indices]
            vprint(self.quiet, f"Kept {len(data_filtered)}/{len(self.data)} relations.")
        else:
            data_filtered = self.data
        v, b, p = zip(*data_filtered)
        bounds = [(-self.max_as, min(self.max_as, bi)) for bi in b]
        bp = PyIneqBP(v, bounds, p, None, prior_ls)
        if self.threads is not None:
            bp.set_nthreads(self.threads)

        def solver(k):
            guess = solve_bp(bp, self.max_iter, k, quiet=self.quiet)
            self.iterations = bp.get_niter()
            return guess

        super().construct(solver)
