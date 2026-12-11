import time
import gc
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from dist_types import DistType
from samplers import *
from solvers import *
from util import compare_guess, vprint
from .params import *
from .util import (
    concatenate_samples,
    profile_bp_key_recovery,
    run_attack_subkey,
    run_solvers,
    run_trial_cilwe_q,
    validate_ms,
)
from samplers.distributions import bootle_table3_prior, bootle_table3_secret
from samplers.attack.interface import attack_key_gen
from samplers.attack.param import params_for_tau


def run_experiment_ilwe(params, quiet):
    n = 256
    check_params(params, required_ilwe, optional_ilwe)
    ms = params["ms"]
    validate_ms(ms)
    tau = params["tau"]
    dist_a = DistType(params["dist_a"])
    dist_e = DistType(params["dist_e"])
    dist_param_a = params["dist_param_a"]
    dist_param_e = params["dist_param_e"]
    seed = params.get("seed")
    params["seed"] = seed
    enable_bp = params.get("enable_bp", True)
    params["enable_bp"] = enable_bp
    enable_linreg = params.get("enable_linreg", True)
    params["enable_linreg"] = enable_linreg
    max_iter = params.get("max_iter", 50)
    params["max_iter"] = max_iter
    filter = params.get("filter", None)
    params["filter"] = filter
    secret = params.get("secret")
    params["secret"] = secret
    rng = np.random.default_rng(seed)
    vprint(quiet, f"Parameters:\n{json.dumps(params, indent=2)}")
    dist_a = (dist_a, dist_param_a)
    dist_e = (dist_e, dist_param_e)
    k = 2
    dist_s = (DistType.UNIFORM, k)
    if secret is None:
        key_prior = {v: 1 / (2 * k + 1) for v in range(-k, k + 1)}
        s = None
    elif secret == "bootle_table3":
        key_prior = bootle_table3_prior(n)
        s = bootle_table3_secret(n, rng)
    else:
        raise ValueError(f"Unknown ILWE secret: {secret}")
    a, z, s, _ = ilwe_sample(n, max(ms), dist_a, dist_e, dist_s, tau, rng=rng, quiet=quiet, s=s)
    results = {}
    bp_succeeded = False
    for m in ms:
        vprint(quiet, "=" * 20 + f" {m} samples" + "=" * 20)
        solvers = []
        if enable_bp and bp_succeeded:
            results["BP-ILWE"]["correct"].append((m, n))
            results["BP-ILWE"]["distance"].append((m, 0.0))
        elif enable_bp:
            solver = BPILWESolver(
                s, filter, max_iter, key_prior, dist_a, dist_e, tau, n, quiet=quiet
            )
            solvers.append(solver)
        if enable_linreg:
            solver = LinRegSolver(s, ScaleMode.DISABLED, noise_dist=None, quiet=quiet)
            solvers.append(solver)
        local_results = run_solvers(solvers, a[:m], z[:m], None, quiet=quiet)
        for solver in solvers:
            name = solver.get_name()
            if name not in results:
                results[name] = {}
                results[name]["correct"] = []
                results[name]["distance"] = []
            results[name]["correct"].append((m, local_results[name][0]))
            results[name]["distance"].append(
                (m, float(local_results[name][1]))
            )
            if name == "BP-ILWE" and solver.is_fully_recovered():
                bp_succeeded = True
        if all(solver.is_fully_recovered() for solver in solvers):
            break
    return results, params


def run_experiment_cilwe_m(params, quiet):
    check_params(params, required_cilwe_m, optional_cilwe_m)
    ms = params["ms"]
    q = params["q"]
    results = {}
    enable_bp, enable_cauchy, max_iter, filter, seed, tau, error_abs = (
        get_opt_param_cilwe(params)
    )
    rng = np.random.default_rng(seed)
    assert optional_cilwe_m <= params.keys()
    variant_params = params_for_tau(tau)
    key_prior = {v: 1 / (2 * variant_params.ETA + 1) for v in range(-variant_params.ETA, variant_params.ETA + 1)}
    for m in ms:
        vprint(quiet, "=" * 20 + f" {m} samples " + "=" * 20)
        a, z, s = cilwe_sample(
            n=m,
            q=q,
            tau=tau,
            beta=None,
            dim=variant_params.N,
            eta=variant_params.ETA,
            rng=rng,
        )
        solvers = []
        if enable_bp:
            solver = BPCILWESolver(filter, max_iter, s, key_prior, error_abs, tau, variant_params.ETA)
            solvers.append(solver)
        if enable_cauchy:
            solver = CauchyRegSolver(s, tau, variant_params.ETA)
            solvers.append(solver)
        local_results = run_solvers(solvers, a, z, q)
        for solver in solvers:
            name = solver.get_name()
            if name not in results:
                results[name] = {}
                results[name] = {}
                results[name]["correct"] = []
                results[name]["distance"] = []
            results[name]["correct"].append((m, local_results[name][0]))
            results[name]["distance"].append(
                (m, float(local_results[name][1]))
            )
        if all(solver.is_fully_recovered() for solver in solvers):
            break
    return results, params


def run_experiment_cilwe_q(params, quiet):
    check_params(params, required_cilwe_q, optional_cilwe_q)
    qs = params["qs"]
    m_max = params["m_max"]
    M_GRANULARITY = params["m_granularity"]
    M_TOLERANCE = params["m_tolerance"]
    m_min = params.get("m_min", 300)
    params["m_min"] = m_min
    expansion_factor = params.get("m_expansion_factor", 2)
    if expansion_factor <= 1:
        raise ValueError("m_expansion_factor must be greater than 1")
    params["m_expansion_factor"] = expansion_factor
    get_opt_param_cilwe(params)
    rng = np.random.default_rng(params["seed"])
    assert optional_cilwe_q <= params.keys()
    variant_params = params_for_tau(params["tau"])
    key_prior = {v: 1 / (2 * variant_params.ETA + 1) for v in range(-variant_params.ETA, variant_params.ETA + 1)}

    solver_names = []
    if params["enable_bp"]:
        solver_names.append("BP-CILWE")
    if params["enable_cauchy"]:
        solver_names.append("CauchyReg")
    results = {q: {name: {"correct": [], "distance": []} for name in solver_names} for q in qs}

    required_relations = {name: [] for name in solver_names}
    for q in qs:
        # Sample m_max samples
        a, z, s = cilwe_sample(
            n=m_max,
            q=q,
            tau=params["tau"],
            beta=None,
            dim=variant_params.N,
            eta=variant_params.ETA,
            rng=rng)
        samples = (a, z)

        for solver_name in solver_names:
            m_bad = None
            m_good = None
            m = m_min
            while True:
                (correct, distance), succeeded = run_trial_cilwe_q(
                    solver_name=solver_name,
                    q=q,
                    m=m,
                    params=params,
                    eta=variant_params.ETA,
                    key_prior=key_prior,
                    samples=samples,
                    secret=s,
                    quiet=quiet)

                results[q][solver_name]["correct"].append((m, correct))
                results[q][solver_name]["distance"].append((m, distance))

                if succeeded:
                    m_good = m
                else:
                    m_bad = m

                if m_good is None:
                    if m == m_max: # End search: reached m_max
                        print(f"{solver_name} failed to recover for q={q} with m_max={m_max}")
                        break
                    # Expand m until successful.
                    expanded = expansion_factor * m
                    steps = int(np.ceil((expanded - m_min) / M_GRANULARITY))
                    m = min(m_max, max(m + M_GRANULARITY, m_min + steps * M_GRANULARITY))
                else:
                    if m_bad is None or m_good - m_bad <= max(M_GRANULARITY, M_TOLERANCE * m_bad):
                        break # End search: found best m
                    steps = (m_good - m_bad) // M_GRANULARITY
                    m = m_bad + max(1, steps // 2) * M_GRANULARITY

            required_relations[solver_name].append((q, m_good))
        gc.collect()

    results["required_relations"] = required_relations

    return results, params


def run_experiment_attack_m(params, quiet):
    check_params(params, required_attack_m, optional_attack_m)
    ms = params["ms"]
    q = params["q"]
    results = {"signature_count": []}
    reuse_samples = params.get("reuse_samples", False)
    params["reuse_samples"] = reuse_samples
    if reuse_samples:
        validate_ms(ms)
    enable_bp, enable_linreg, enable_cauchy, max_iter, filter_percentage, seed, all_bits = (
        get_opt_param_attack(params)
    )
    attack_threads = params["attack_threads"]
    print_steps = params["print_steps"]
    rng = np.random.default_rng(seed)
    packed_key, _, s2, rng = attack_key_gen(rng)
    assert optional_attack_m <= params.keys()
    k = 2
    key_prior = {v: 1 / (2 * k + 1) for v in range(-k, k + 1)}
    previous_m = 0

    solver_succeeded = {}
    if enable_bp:
        solver_succeeded["BP-Ineq"] = False
    if enable_linreg:
        solver_succeeded["LinReg"] = False
    if enable_cauchy:
        solver_succeeded["CauchyReg"] = False

    for m in ms:
        num_ineq_to_keep = None if filter_percentage is None else max(1, m * filter_percentage // 100)
        vprint(quiet, "=" * 20 + f" {m} samples" + "=" * 20)
        if reuse_samples:
            if previous_m == 0:
                ilwe, ineq, _, _, p, signature_count = attack_sample(
                    m,
                    q,
                    all_bits,
                    packed_key=packed_key,
                    rng=rng,
                    quiet=quiet,
                    threads=attack_threads,
                    print_steps=print_steps
                )
            else:
                new_ilwe, new_ineq, _, _, p, new_signature_count = attack_sample(
                    m - previous_m,
                    q,
                    all_bits,
                    packed_key=packed_key,
                    rng=rng,
                    quiet=quiet,
                    threads=attack_threads,
                    print_steps=print_steps
                )
                ilwe = concatenate_samples(ilwe, new_ilwe)
                if enable_bp and not solver_succeeded["BP-Ineq"]:
                    ineq = concatenate_samples(ineq, new_ineq)
                del new_ilwe, new_ineq
                signature_count += new_signature_count
            previous_m = m
        else:
            ilwe, ineq, _, _, p, signature_count = attack_sample(m, q, all_bits, packed_key=packed_key, rng=rng, quiet=quiet, threads=attack_threads, print_steps=print_steps)
        if not enable_bp or solver_succeeded["BP-Ineq"]:
            ineq = None
        results["signature_count"].append((m, signature_count))
        print(f"Finished sampling {m} relations. Starting solvers.", flush=True)
        guesses = {}

        # Run solvers
        subkey_solver_threads = max(1, params["attack_threads"])
        for k in range(PARAM.K):
            local_results = run_attack_subkey((
                (ilwe[0][k], ilwe[1][k]),
                (ineq[0][k], ineq[1][k]) if enable_bp and not solver_succeeded["BP-Ineq"] else None,
                s2[k],
                p,
                enable_bp and not solver_succeeded["BP-Ineq"],
                enable_linreg,
                enable_cauchy,
                num_ineq_to_keep,
                max_iter,
                key_prior,
                quiet,
                subkey_solver_threads
            ))

            for name, guess in local_results.items():
                if name not in guesses:
                    guesses[name] = [None for _ in range(PARAM.K)]
                guesses[name][k] = guess

            del local_results
            gc.collect()

        key = np.concatenate([np.asarray(s2[k]) for k in range(PARAM.K)])
        for name in guesses:
            guess = np.concatenate(
                [np.asarray(guesses[name][k]) for k in range(PARAM.K)]
            )
            distance, correct = compare_guess(guess, key)
            if name not in results:
                results[name] = {}
                results[name]["correct"] = []
                results[name]["distance"] = []
            results[name]["correct"].append((m, correct))
            results[name]["distance"].append((m, float(distance)))
            solver_succeeded[name] = (distance == 0)

        gc.collect()

        if all(solver_succeeded.values()):
            break
    return results, params


def run_experiment_filter(params, quiet):
    check_params(params, required_filter, optional_filter)
    m_ilwe = params["m_ilwe"]
    m_cilwe = params["m_cilwe"]
    filters_cilwe = params["filters_cilwe"]
    filters_ilwe = params["filters_ilwe"]
    seed = params.get("seed")
    params["seed"] = seed
    max_iter = params.get("max_iter", 50)
    params["max_iter"] = max_iter
    q = params.get("q", 0.7)
    params["q"] = q
    tau = params.get("tau", 39)
    params["tau"] = tau
    variant_params = params_for_tau(tau)
    error_abs = params.get("error_abs", 2 * tau * variant_params.ETA)
    params["error_abs"] = error_abs
    n = variant_params.N
    rng = np.random.default_rng(seed)
    dist_a = DistType(params["dist_a"])
    dist_e = DistType(params["dist_e"])
    dist_param_a = params["dist_param_a"]
    dist_param_e = params["dist_param_e"]
    dist_a = (dist_a, dist_param_a)
    dist_e = (dist_e, dist_param_e)
    key_prior = {v: 1 / (2 * variant_params.ETA + 1) for v in range(-variant_params.ETA, variant_params.ETA + 1)}
    results = {
        "cilwe": {"correct": [], "distance": [], "time": []},
        "ilwe": {"correct": [], "distance": [], "time": []},
    }
    cilwe_secret = cilwe_keygen(length=n, eta=variant_params.ETA, rng=rng)
    cilwe_a = None
    cilwe_z = None

    for filter in filters_cilwe:

        if cilwe_a is None:
            cilwe_a, cilwe_z, _ = cilwe_sample(
                n=m_cilwe,
                q=q,
                tau=tau,
                beta=cilwe_secret,
                dim=n,
                eta=variant_params.ETA,
                rng=rng,
            )
        vprint(quiet, "=" * 20 + f" {filter=} " + "=" * 20)
        start = time.perf_counter()
        solver = BPCILWESolver(filter, max_iter, cilwe_secret, key_prior, error_abs, tau, variant_params.ETA, quiet=quiet, threads=1)
        solver.add_relations(cilwe_a, cilwe_z, q)
        solver.construct()
        correct, distance, _ = solver.solve()
        elapsed = time.perf_counter() - start
        results["cilwe"]["correct"].append((filter, correct))
        results["cilwe"]["distance"].append((filter, distance))
        results["cilwe"]["time"].append((filter, elapsed))

    ilwe_secret = ilwe_keygen(length=n, dist=(DistType.UNIFORM, variant_params.ETA), rng=rng)
    ilwe_a = None
    ilwe_z = None

    for filter in filters_ilwe:

        if ilwe_a is None:
            ilwe_a, ilwe_z, _, _ = ilwe_sample(
                n=n,
                m=m_ilwe,
                dist_a=dist_a,
                dist_e=dist_e,
                dist_s=(DistType.UNIFORM, variant_params.ETA),
                tau=tau,
                s=ilwe_secret,
                rng=rng,
                quiet=quiet,
            )
        start = time.perf_counter()
        solver = BPILWESolver(ilwe_secret, filter, max_iter, key_prior, dist_a, dist_e, tau, n, quiet=quiet, threads=1)
        solver.add_relations(ilwe_a, ilwe_z)
        solver.construct()
        correct, distance, _ = solver.solve()
        elapsed = time.perf_counter() - start
        results["ilwe"]["correct"].append((filter, correct))
        results["ilwe"]["distance"].append((filter, distance))
        results["ilwe"]["time"].append((filter, elapsed))

    return results, params


def run_experiment_filter_attack(params, quiet):
    check_params(params, required_filter_attack, optional_filter_attack)
    ms = params["ms"]
    validate_ms(ms)
    filters = params["filters"]
    filter_types = params.setdefault("filter_types", ["info_gain"])
    seed = params.setdefault("seed", None)
    max_iter = params.setdefault("max_iter", 50)
    all_bits = params.setdefault("all_bits", False)
    attack_threads = params.setdefault("attack_threads", 1)
    print_steps = params.setdefault("print_steps", 5000)
    q = params["q"]

    # Sample key
    rng = np.random.default_rng(seed)
    packed_key, _, s2, rng = attack_key_gen(rng)
    key_prior = {v: 1 / (2 * PARAM.ETA + 1) for v in range(-PARAM.ETA, PARAM.ETA + 1)} # Uniform key prior

    # Initialize results and counters
    results = {
        "attack": {t: {"correct": [], "distance": [], "time": [], "max_ram_gb": []} for t in filter_types},
        "search": {"correct": [], "distance": []},
        "required_relations": [(q, None)]
    }
    ineq = None
    previous_m = 0

    # Find the required number of relations for key recovery
    for m in ms:
        vprint(quiet, "=" * 20 + f" baseline {m=} " + "=" * 20)
        additional_m = m - previous_m
        _, new_ineq, _, _, p, _ = attack_sample(
            additional_m,
            q, 
            all_bits,
            packed_key=packed_key,
            rng=rng,
            quiet=quiet,
            threads=attack_threads,
            print_steps=print_steps
        )
        ineq = new_ineq if ineq is None else concatenate_samples(ineq, new_ineq)
        del new_ineq
        previous_m = m
        correct, distance, _, _ = profile_bp_key_recovery(ineq, s2, p, key_prior, max_iter, None, quiet, threads=attack_threads)
        results["search"]["correct"].append((m, correct))
        results["search"]["distance"].append((m, distance))
        if distance == 0:
            results["required_relations"] = [(q, m)]
            break
    else:
        vprint(quiet, "No full key recovery on the configured ms grid")
        return results, params

    # Use m from last code block and profile recovery rates, runtime and RAM for each filter at each filter_percentage
    for percentage in filters:
        to_keep = max(1, m * percentage // 100)
        vprint(quiet, "=" * 20 + f" attack {percentage}% ({to_keep} relations) " + "=" * 20)
        for filter_type in filter_types:
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
                args = ineq, s2, p, key_prior, max_iter, to_keep, quiet, filter_type, attack_threads
                correct, distance, elapsed, ram = executor.submit(profile_bp_key_recovery, *args).result()
            results["attack"][filter_type]["correct"].append((percentage, correct))
            results["attack"][filter_type]["distance"].append((percentage, distance))
            results["attack"][filter_type]["time"].append((percentage, elapsed))
            results["attack"][filter_type]["max_ram_gb"].append((percentage, ram))
    
    return results, params
