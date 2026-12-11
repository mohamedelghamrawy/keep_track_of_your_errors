import json

import numpy as np

from utils import DILITHIUM_K, DILITHIUM_N, PROJECT_DIR, RESULTS_DIR, _average_recovery_curve, first_success, signature_count_at

DATA_DIR = PROJECT_DIR / "plots" / "data"
PLOTS_DIR = PROJECT_DIR / "plots"


def plot_ilwe_uniform_e():
    data = {}

    result_patterns = {
        "secret_sparse": "paper_ilwe_tau_256_secret_bootle_table3_a_uniform_*_e_uniform_*.json"
    }

    for secret_type, pattern in result_patterns.items():
        for path in RESULTS_DIR.glob(pattern):
            result = json.loads(path.read_text())
            params = result["base_params"]
            a_width = params["dist_param_a"]
            error_width = params["dist_param_e"]

            for solver in result["average"]:
                required_relations_per_run = [first_success(run, solver, target=DILITHIUM_N) for run in result["runs"]]
                mean_required_relations = np.mean(required_relations_per_run)

                key = (secret_type, a_width, solver)
                if key not in data:
                    data[key] = []
                data[key].append((error_width, mean_required_relations))

    for (secret_type, a_width, solver), points in data.items():
        output_dir = DATA_DIR

        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"ilwe_uniform_e_{secret_type}_a_uniform_{a_width}_{solver}.dat"

        rows = ["error_width samples"]
        rows.extend(f"{error_width} {samples}" for error_width, samples in sorted(points))
        output_file.write_text("\n".join(rows) + "\n")


def plot_ilwe_secret_sparsity():
    uniform = json.loads((RESULTS_DIR / "paper_ilwe_tau_256_a_uniform_1_e_uniform_120.json").read_text())
    sparse = json.loads((RESULTS_DIR / "paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_120.json").read_text())
    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for solver in ("BP-ILWE", "LinReg"):
        uniform_curve = dict(_average_recovery_curve(uniform["runs"], solver, target=DILITHIUM_N))
        sparse_curve = dict(_average_recovery_curve(sparse["runs"], solver, target=DILITHIUM_N))
        samples = sorted(uniform_curve.keys() | sparse_curve.keys())
        rows = ["samples uniform sparse"]
        for sample_count in samples:
            rows.append(f"{sample_count:g} {uniform_curve.get(sample_count, float('nan')):g} {sparse_curve.get(sample_count, float('nan')):g}")
        (output_dir / f"ilwe_secret_sparsity_{solver}.dat").write_text("\n".join(rows) + "\n")


def plot_a_sparsity():
    taus = (39, 60, 256)
    results = {tau: json.loads((RESULTS_DIR / f"paper_ilwe_tau_{tau}_a_20_e_10.json").read_text()) for tau in taus}
    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for solver in ("BP-ILWE", "LinReg"):
        curves = {}
        for tau, result in results.items():
            curves[tau] = dict(_average_recovery_curve(result["runs"], solver, target=DILITHIUM_N))
        samples = sorted({sample for curve in curves.values() for sample in curve})
        rows = ["samples tau39 tau60 tau256"]
        rows.extend(f"{sample:g} " + " ".join(f"{curves[tau].get(sample, float('nan')):g}" for tau in taus) for sample in samples)
        (output_dir / f"ilwe_a_sparsity_{solver}.dat").write_text("\n".join(rows) + "\n")


def plot_e_dist():
    errors = {"dgaussian": "paper_ilwe_tau_256_a_1_e_10.json", "uniform": "paper_ilwe_tau_256_a_uniform_1_e_uniform_17.json"}
    results = {error: json.loads((RESULTS_DIR / path).read_text()) for error, path in errors.items()}
    solvers = {"bp": "BP-ILWE", "ols": "LinReg"}
    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for error, result in results.items():
        curves = {}
        for name, solver in solvers.items():
            curves[name] = dict(_average_recovery_curve(result["runs"], solver, target=DILITHIUM_N))
        samples = sorted({sample for curve in curves.values() for sample in curve})
        rows = ["samples bp ols"]
        rows.extend(f"{sample:g} " + " ".join(f"{curves[name].get(sample, float('nan')):g}" for name in solvers) for sample in samples)
        (output_dir / f"ilwe_e_dist_{error}.dat").write_text("\n".join(rows) + "\n")


def plot_cilwe_q():
    data = {}

    for path in RESULTS_DIR.glob("paper_cilwe_q_tau_*.json"):
        result = json.loads(path.read_text())
        tau = result["base_params"]["tau"]
        for solver, points in result["average"]["required_relations"].items():
            data.setdefault((tau, solver), []).extend(points)

    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for (tau, solver), points in data.items():
        output_file = output_dir / f"cilwe_q_tau_{tau}_{solver}.dat"
        rows = ["q samples"]
        for q, samples in sorted(points):
            if samples is None:
                samples = float("nan")
            rows.append(f"{q:g} {samples:g}")
        output_file.write_text("\n".join(rows) + "\n")


def plot_cilwe_q_high_q():
    data = {}
    taus = (39, 49, 60)

    for tau in taus:
        path = RESULTS_DIR / f"paper_cilwe_q_high_q_tau_{tau}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        points = result["average"]["required_relations"]["BP-CILWE"]
        data[tau] = dict(points)

    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "cilwe_q_high_q.dat"
    q_values = sorted({q for points in data.values() for q in points})
    rows = ["q " + " ".join(f"tau{tau}" for tau in taus)]
    for q in q_values:
        samples = [data.get(tau, {}).get(q) for tau in taus]
        samples = [float("nan") if value is None else value for value in samples]
        rows.append(f"{q:g} " + " ".join(f"{value:g}" for value in samples))
    output_file.write_text("\n".join(rows) + "\n")


def plot_attack_m_with_noise():
    """
    Plot the mean signatures needed for full recovery by bit error rate.
    For each run, find signatures needed. Then, save mean signatures.
    """
    data = {}

    for path in RESULTS_DIR.glob("paper_attack_q_*.json"):
        result = json.loads(path.read_text())
        error_rate = 1 - result["base_params"]["q"]

        for solver in result["average"]:
            if solver == "signature_count":
                continue

            signature_counts = []
            for run in result["runs"]:
                relations = first_success(run, solver, target=DILITHIUM_N * DILITHIUM_K, default=None)
                if relations is not None:
                    signature_counts.append(signature_count_at(run, relations))

            data.setdefault(solver, []).append((error_rate, np.mean(signature_counts)))

    output_dir = DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for solver, points in data.items():
        rows = ["error_rate signatures"]
        rows.extend(f"{error_rate:g} {signatures:g}" for error_rate, signatures in sorted(points))
        (output_dir / f"attack_m_with_noise_{solver}.dat").write_text("\n".join(rows) + "\n")


def main():
    plot_ilwe_uniform_e()
    plot_ilwe_secret_sparsity()
    plot_a_sparsity()
    plot_e_dist()
    plot_cilwe_q()
    plot_cilwe_q_high_q()
    plot_attack_m_with_noise()


if __name__ == "__main__":
    main()
