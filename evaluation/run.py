import numpy as np
import json
import copy
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from util import vprint

from .experiments import (
    run_experiment_filter,
    run_experiment_filter_attack,
    run_experiment_ilwe,
    run_experiment_attack_m,
    run_experiment_cilwe_m,
    run_experiment_cilwe_q,
)

# Claude Opus 4.8 starts here
from concurrent.futures import ProcessPoolExecutor, as_completed


def _run_once(task):
    path, params = task
    result = run_experiment(params, quiet=True)
    return path, result


def run_jsons(files, repeat, workers=None):
    loaded = {}
    tasks = []
    for f in files:
        with open(f, "r") as fh:
            params = json.load(fh)
        loaded[f] = params
        for i in range(repeat):
            p = copy.deepcopy(params)
            if p.get("seed") is not None:
                p["seed"] = params["seed"] + i
            tasks.append((f, p))

    runs_by_file = {f: [] for f in files}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run_once, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(tasks), dynamic_ncols=True):
            path, result = fut.result()
            runs_by_file[path].append(result)
            if len(runs_by_file[path]) == repeat:
                params = loaded[path]
                results = {
                    "runs": runs_by_file[path],
                    "average": average_runs(runs_by_file[path]),
                    "base_params": params,
                }
                print(f"Base params:\n{json.dumps(params, indent=2)}\n")
                print(f"Results:\n{json.dumps(results, indent=2)}\n\n")
                save(results, params["ofile"])
# Claude Opus 4.8 ends here


def run_json(file, repeat):
    with open(file, "r") as f:
        params = json.load(f)

    params_copy = copy.deepcopy(params)
    all_runs = []
    for _ in tqdm(range(repeat), dynamic_ncols=True):
        local_results = run_experiment(copy.deepcopy(params), quiet=False)
        all_runs.append(local_results)
        if params.get("seed") is not None:
            params["seed"] += 1

    results = {
        "runs": all_runs,
        "average": average_runs(all_runs),
        "base_params": params_copy,
    }
    print()
    print(json.dumps(results, indent=2))
    save(results, params["ofile"])


def average_runs(all_runs):
    def avg_values(values):
        if None in values:
            return None
        return float(np.mean(values))

    def avg(nodes):
        if isinstance(nodes[0], dict):
            return {k: avg([n[k] for n in nodes]) for k in nodes[0]}
        
        if isinstance(nodes[0], tuple):
            return tuple(float(np.mean([node[i] for node in nodes]))
                  for i in range(len(nodes[0]))
            )

        grouped = {}
        for n in nodes:
            for x, v in n:
                grouped.setdefault(x, []).append(v)
        return [(x, avg_values(grouped[x])) for x in sorted(grouped)]

    runs = [{k: v for k, v in r.items() if k != "params"} for r in all_runs]
    return avg(runs)


def save(results, ofile):
    p = Path(ofile)
    if p.exists():
        ofile = str(
            p.with_stem(p.stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        )
        print(f"File already exists. Writing to {ofile} instead.")
    Path(ofile).parent.mkdir(parents=True, exist_ok=True)
    with open(ofile, "w") as f:
        json.dump(results, f, indent=4)
    pass


def run_experiment(params, quiet=False):
    assert "ofile" in params, "Output (ofile param) file not specified."
    if params["name"] == "ilwe":
        results, params = run_experiment_ilwe(params, quiet)
    elif params["name"] == "cilwe_m" or (
        params["name"] == "cilwe" and "ms" in params and "qs" not in params
    ):
        results, params = run_experiment_cilwe_m(params, quiet)
    elif params["name"] == "cilwe_q" or (
        params["name"] == "cilwe" and "qs" in params and "ms" not in params
    ):
        results, params = run_experiment_cilwe_q(params, quiet)
    elif params["name"] == "attack_m" or (
        params["name"] == "attack" and "ms" in params and "qs" not in params
    ):
        results, params = run_experiment_attack_m(params, quiet)
    elif params["name"] == "filter":
        results, params = run_experiment_filter(params, quiet)
    elif params["name"] == "filter_attack":
        results, params = run_experiment_filter_attack(params, quiet)
    else:
        raise ValueError("Unknown experiment. Options: ilwe, cilwe_q, cilwe_m, attack_m, filter, filter_attack")
    results["params"] = params
    vprint(quiet, f"Results: {results}")
    return results
