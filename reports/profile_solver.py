def configure_threads():
    import os

    variables = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "RAYON_NUM_THREADS")

    threads = int(os.environ.get("THREADS", "1"))
    for variable in variables:
        os.environ[variable] = str(threads)
    return threads


# Configure native threads before importing numerical libraries.
THREADS = configure_threads()

import gc
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import click
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dist_types import DistType
from evaluation.run import save
from noise_type import NoiseType
from reports.utils import first_success
from samplers import attack_sample, cilwe_sample, ilwe_sample
from samplers.attack.param import params_for_tau
from samplers.distributions import bootle_table3_prior, bootle_table3_secret
from solvers import *
from util import peak_ram_gb

SOLVERS = {
    "ilwe": ("BP-ILWE", "LinReg"),
    "cilwe": ("BP-CILWE", "CauchyReg"),
    "attack": ("BP-Ineq", "LinReg")
}


def sample(params, m, seed):
    rng = np.random.default_rng(seed)
    if params["family"] == "attack":
        ilwe, ineq, _, key, _, _ = attack_sample(
            m=m, 
            q=params["q"], 
            leak_all=True, # Mathematically equivalent to False, collection time not included
            rng=rng,
            quiet=True, 
            threads=1, 
            print_steps=10**9)
        return {"BP": ineq, "Reg": ilwe}, np.asarray(key)
    if params["family"] == "ilwe":
        if params.get("secret") == "bootle_table3":
            secret = bootle_table3_secret(256, rng)
        else:
            secret = None
        a, z, key, _ = ilwe_sample(
            n=256,
            m=m,
            dist_a=(DistType(params["dist_a"]), params["dist_param_a"]),
            dist_e=(DistType(params["dist_e"]), params["dist_param_e"]),
            dist_s=(DistType.UNIFORM, 2),
            tau=params["tau"],
            s=secret,
            rng=rng,
            quiet=True)
    else:
        secret = None
        a, z, key = cilwe_sample(
            n=m,
            q=params["q"],
            tau=params["tau"],
            beta=secret,
            dim=256, 
            eta=params["eta"],
            rng=rng)
    relations = np.asarray(a)[None, ...], np.asarray(z)[None, ...]
    return {"BP": relations, "Reg": relations}, np.asarray(key)[None, ...]


def profile_one_method(name, params, a, z, key):
    with threadpool_limits(limits=THREADS):
        start = perf_counter()
        success, iterations = solve(name, params, a, z, key)
        elapsed = perf_counter() - start
        peak = peak_ram_gb()
    return {"solver_time": elapsed,
            "max_ram_gb": peak,
            "success": success,
            "bp_iterations": sum(iterations) if iterations else None,
            "bp_iterations_per_subkey": iterations or None}


def solve(name, params, a, z, key):
    eta, tau = params["eta"], params["tau"]

    if params.get("secret") == "bootle_table3":
        prior = bootle_table3_prior(256) 
    else:
        prior = {v: 1 / (2 * eta + 1) for v in range(-eta, eta + 1)}

    success = True
    iterations = []
    for ai, zi, subkey in zip(a, z, key):
        common = dict(key=subkey, quiet=True)
        if name.startswith("BP-"):
            common.update(filter=params.get("filter"), max_iter=params["max_iter"], key_prior=prior, threads=THREADS)
        if name == "BP-ILWE":
            solver = BPILWESolver(**common, 
                                  tau=tau, 
                                  dist_a=(DistType(params["dist_a"]), params["dist_param_a"]),
                                  dist_e=(DistType(params["dist_e"]), params["dist_param_e"]))
        elif name == "BP-CILWE":
            solver = BPCILWESolver(**common, 
                                   tau=tau, 
                                   eta=eta, 
                                   error_abs=params.get("error_abs", 2 * eta * tau))
        elif name.startswith("BP-Ineq"):
            filter_percentage = params.get("filter")
            if "ms" in params and filter_percentage is not None:
                common["filter"] = max(1, len(ai) * filter_percentage // 100)
            filter_type = "info_gain" if name == "BP-Ineq" else name.removeprefix("BP-Ineq-")
            solver = BPIneqSolver(**common, tau=tau, filter_type=filter_type)
        elif name == "CauchyReg":
            solver = CauchyRegSolver(**common, tau=tau, eta=eta)
        else:
            attack = params["family"] == "attack"
            known = "qs" in params
            scale = (ScaleMode.KNOWN if known else ScaleMode.UNKNOWN) if attack else ScaleMode.DISABLED
            solver = LinRegSolver(**common, 
                                  scale_mode=scale, 
                                  noise_dist=(NoiseType.PROB, params["q"]) if attack else None)
        if name != "LinReg":
            ai, zi = ai.tolist(), zi.tolist()
        if name in ("BP-CILWE", "CauchyReg") or name.startswith("BP-Ineq"):
            solver.add_relations(ai, zi, params["q"])
        else:
            solver.add_relations(ai, zi)
        solver.construct()
        _, distance, _ = solver.solve()
        
        if name.startswith("BP-"):
            iterations.append(solver.iterations)
        success = success and distance == 0
        del solver
        gc.collect()
    return success, iterations


def recovery_starts(params, history):
    starts = {}
    names = SOLVERS[params["family"]]
    if params["family"] == "attack":
        bp_names = tuple(
            "BP-Ineq" if t == "info_gain" else f"BP-Ineq-{t}"
            for t in params.get("filter_types", ["info_gain"])
        ) if params.get("enable_bp", True) else ()
        names = bp_names + (("LinReg",) if params.get("enable_linreg", True) else ())
    for name in names:
        recovered = []
        tested = []
        for run in history["runs"]:
            node = run.get(str(params["q"]), run.get(f"{params['q']:g}", {})) if "qs" in params else run
            history_name = name
            if name.startswith("BP-Ineq-") and name not in node:
                history_name = "BP-Ineq"
            tested.extend(m for m, _ in node.get(history_name, {}).get("correct", []))
            if "required_relations" in run:
                recovered.extend(m for q, m in run["required_relations"].get(name, [])
                                 if m is not None and np.isclose(q, params["q"]))
            else:
                m = first_success(node, history_name, target=1024 if params["family"] == "attack" else 256, default=None)
                if m is not None:
                    recovered.append(m)
        starts[name] = min(recovered) if recovered else max(tested)
    return starts


def m_sequence(params, start, cap, step):
    if "ms" in params:
        return sorted(m for m in set(params["ms"]) | {start} if start <= m <= cap)
    return list(range(start, cap + 1, step))


def profile_method(name, params, samples, key, ms):
    a, z = samples["BP" if name.startswith("BP-") else "Reg"]
    for m in ms:
        click.echo(f"{name}: m={m}")
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
            measured = executor.submit(profile_one_method, name, params, a[:, :m], z[:, :m], key).result()
        if measured["success"]:
            return dict(solver=name, m=m, **measured)
    return {"solver": name, "m": None, "solver_time": None, "max_ram_gb": None,
            "success": False, "bp_iterations": None, "bp_iterations_per_subkey": None}


def load_config(ctx, param, config):
    params = json.loads(config.read_text())
    ctx.obj = params
    ctx.default_map = {
        name: params[name] for name in ("q", "max_iter", "m_max", "m_granularity") 
        if name in params
    }
    ctx.default_map["results"] = params["ofile"]
    if "m_max" not in params:
        if "ms" in params:
            ctx.default_map["m_max"] = max(params["ms"])
        elif "m" in params:
            ctx.default_map["m_max"] = params["m"]
    return config


@click.command()
@click.argument("config", type=click.Path(path_type=Path), callback=load_config, is_eager=True)
@click.option("--seed", type=int, default=0)
@click.option("--q", type=float)
@click.option("--results", type=click.Path(path_type=Path))
@click.option("--output", type=click.Path(path_type=Path))
@click.option("--max-iter", type=int, default=50, show_default=True)
@click.option("--m-max", type=int)
@click.option("--m-granularity", type=int)
@click.pass_context
def main(ctx, config, seed, q, results, output, max_iter, m_max, m_granularity):
    params = ctx.obj
    params.update(family=params["name"].split("_")[0], tau=params.get("tau", 39))
    params["eta"] = params_for_tau(params["tau"]).ETA if params["family"] == "cilwe" else 2
    params["max_iter"] = max_iter
    if params["family"] != "ilwe":
        params["q"] = q
    starts = recovery_starts(params, json.loads(results.read_text()))
    sequences = {name: m_sequence(params, start, m_max, m_granularity) for name, start in starts.items()}

    # Sample and profile, stop after first success
    click.echo(f"Starting relation counts: {starts}")
    click.echo(f"Sampling {m_max} relations for seed {seed}")
    samples, key = sample(params, m_max, seed)
    profiles = [profile_method(name, params, samples, key, ms) for name, ms in sequences.items()]

    # Save profiling
    q_suffix = f"_q{params['q']:g}" if "qs" in params else ""
    output = output or f"results/profile_{config.stem}{q_suffix}_seed{seed}.json"
    result = {"config": str(config), "results": str(results), "seed": seed, "threads": THREADS,
              "m_max": m_max, "max_iter": max_iter, "profiles": profiles,
              "platform": sys.platform,
              "ram_metric": "VmHWM" if sys.platform == "linux" else "ru_maxrss"}
    if "q" in params:
        result["q"] = params["q"]
    save(result, str(output))
    click.echo(f"Saved profiles for {config}")


if __name__ == "__main__":
    main()
