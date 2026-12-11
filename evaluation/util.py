import numpy as np
import time
import gc
from noise_type import NoiseType
from util import compare_guess, peak_ram_gb, vprint
from samplers import PARAM
from solvers import (
    BPCILWESolver,
    BPIneqSolver,
    CauchyRegSolver,
    LinRegSolver,
    ScaleMode,
)


def validate_ms(ms):
    assert all(
        previous_m < m for previous_m, m in zip(ms, ms[1:])
    ), "ms must be increasing"


def concatenate_samples(samples, new_samples):
    return tuple(
        np.concatenate((old, new), axis=1)
        for old, new in zip(samples, new_samples)
    )


def run_solvers(solvers, a, z, p, quiet=False):
    results = {"plain": {}, "graphs": {}}
    for solver in solvers:
        vprint(quiet, "")
        vprint(quiet, "-" * 10 + f" {solver.get_name()} " + "-" * 10)
        if a is not None:
            if p is None:
                solver.add_relations(a, z)
            else:
                solver.add_relations(a, z, p)
        solver.construct()
        results[solver.get_name()] = solver.solve()
    return results


def run_trial_cilwe_q(solver_name, q, m, params, eta, key_prior, samples, secret, quiet):
    vprint(quiet, "=" * 20 + f" q is {q}, m is {m}" + "=" * 20)

    a, z = samples

    if solver_name == "BP-CILWE":
        solver = BPCILWESolver(
            filter=params["filter"],
            max_iter=params["max_iter"],
            key=secret,
            key_prior=key_prior,
            error_abs=params["error_abs"],
            tau=params["tau"],
            eta=eta,
            quiet=quiet,
            threads=4)
    elif solver_name == "CauchyReg":
        solver = CauchyRegSolver(
            key=secret, 
            tau=params["tau"], 
            eta=eta, 
            quiet=quiet)

    local_results = run_solvers([solver], a[:m], z[:m], q, quiet=quiet)
    correct, distance, _ = local_results[solver_name]
    return (correct, float(distance)), solver.is_fully_recovered()


def run_attack_subkey(args):
    ilwe, ineq, key, p, enable_bp, enable_linreg, enable_cauchy, filter, max_iter, key_prior, quiet, threads = args
    solvers = []
    if enable_bp:
        solver = BPIneqSolver(
            filter=filter,
            max_iter=max_iter,
            key_prior=key_prior,
            key=key,
            tau=39,
            quiet=quiet,
            threads=threads
        )
        solvers.append(solver)
        solver.add_relations(ineq[0].tolist(), ineq[1].tolist(), p)
    if enable_linreg:
        solver = LinRegSolver(
            key=key,
            scale_mode=ScaleMode.UNKNOWN,
            noise_dist=(NoiseType.PROB, p),
            quiet=quiet
        )
        solver.add_relations(ilwe[0], ilwe[1])
        solvers.append(solver)
    if enable_cauchy:
        solver = CauchyRegSolver(key=key, tau=39, eta=2, quiet=quiet)
        solver.add_relations(ilwe[0].tolist(), ilwe[1].tolist(), None)
        solvers.append(solver)
    results = run_solvers(solvers, a=None, z=None, p=None, quiet=quiet)
    return {solver.get_name(): results[solver.get_name()][2] for solver in solvers}


def profile_bp_key_recovery(ineq, s2, p, key_prior, max_iter, filter, quiet, filter_type="info_gain", threads=1):
    # Used for profiling
    elapsed = 0.0
    guesses = []
    for k in range(PARAM.K):
        start = time.perf_counter()
        solver = BPIneqSolver(
            filter=filter, 
            max_iter=max_iter, 
            key_prior=key_prior,
            key=s2[k], 
            tau=PARAM.TAU, 
            quiet=quiet,
            threads=threads,
            filter_type=filter_type
        )
        solver.add_relations(ineq[0][k].tolist(), ineq[1][k].tolist(), p)
        solver.construct()
        _, _, guess = solver.solve()
        elapsed += time.perf_counter() - start
        guesses.append(guess)
        del solver
        gc.collect()
    
    key = np.concatenate([np.asarray(subkey) for subkey in s2])
    distance, correct = compare_guess(np.concatenate(guesses), key)
    
    return correct, float(distance), elapsed, peak_ram_gb()
