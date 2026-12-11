import json
import pandas as pd
from utils import DILITHIUM_K, RESULTS_DIR


SEEDS = range(10)
METRICS = {
    "Relations": "m",
    "BP iterations": "bp_iterations",
    "Runtime [min:sec]": "solver_time",
    "Peak RAM [MB]": "max_ram_gb",
}


def format_runtime(seconds):
    if pd.isna(seconds):
        return "--"
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def format_value(value, spec):
    return "--" if pd.isna(value) else rf"\num{{{value:{spec}}}}"


def summarize_profiles(base_filename, baseline, bp, q=None):
    suffix = f"_q{q:g}" if q is not None else ""
    rows = []
    for seed in SEEDS:
        path = RESULTS_DIR / f"profile_{base_filename}{suffix}_seed{seed}.json"
        profiles = {}
        if path.exists():
            result = json.loads(path.read_text())
            profiles = {profile["solver"]: profile for profile in result["profiles"]}
        for solver in (baseline, bp):
            profile = profiles.get(solver)
            successful = profile is not None and profile["success"]
            row = {"Solver": solver}
            for metric, field in METRICS.items():
                value = profile.get(field) if successful else None
                if metric == "Peak RAM [MB]" and value is not None:
                    value *= 1000
                if metric == "BP iterations" and solver.startswith("BP-Ineq") and value is not None:
                    value /= DILITHIUM_K
                row[metric] = value
            rows.append(row)

    data = pd.DataFrame(rows)
    means = {}
    for solver in (baseline, bp):
        runs = data[data["Solver"] == solver]
        means[solver] = {}
        for metric in METRICS:
            values = runs[metric]
            means[solver][metric] = values.mean() if values.notna().all() else float("nan")

    ratios = {}
    for metric in METRICS:
        if metric == "BP iterations":
            continue
        base_mean, bp_mean = means[baseline][metric], means[bp][metric]
        ratios[metric] = base_mean / bp_mean if bp_mean > 0 else float("nan")
    return means[baseline], means[bp], ratios


def latex_row(label, baseline, bp, ratios):
    cells = []
    for metric in METRICS:
        if metric == "BP iterations":
            cells.append(format_value(bp[metric], ".3g"))
            continue
        for value in (baseline[metric], bp[metric]):
            if metric == "Runtime [min:sec]":
                cells.append(format_runtime(value))
            else:
                fmt = ".2e" if metric == "Relations" else ".3g"
                cells.append(format_value(value, fmt))
        cells.append(format_value(ratios[metric], ".3g"))
    return label + " & " + " & ".join(cells) + r" \\"


def latex_rows_ilwe():
    rows = []
    for a_width in (1, 5):
        base_filename = f"paper_ilwe_tau_256_secret_bootle_table3_a_uniform_{a_width}_e_uniform_196"
        baseline, bp, ratios = summarize_profiles(base_filename, "LinReg", "BP-ILWE")
        rows.append(latex_row(rf"$B_a = {a_width}$", baseline, bp, ratios))
    return rows


def latex_rows_cilwe(q=0.90):
    rows = []
    for tau, label in ((39, "ML-DSA-44"), (49, r"ML-DSA-65$^{\dagger}$"), (60, "ML-DSA-87")):
        baseline, bp, ratios = summarize_profiles(f"paper_cilwe_q_tau_{tau}", "CauchyReg", "BP-CILWE", q=q)
        rows.append(latex_row(label, baseline, bp, ratios))
    return rows


def latex_rows_attack():
    rows = []
    for q in (1.0, 0.95):
        base_filenname = "paper_attack_q_" + f"{q:.2f}".replace(".", "_")
        baseline, bp, ratios = summarize_profiles(base_filenname, "LinReg", "BP-Ineq")
        label = rf"$p_{{\mathrm{{err}}}} = {1 - q:g}$"
        rows.append(latex_row(label, baseline, bp, ratios))
    return rows


def main():
    rows = latex_rows_ilwe() + latex_rows_cilwe() + latex_rows_attack()
    print("\n".join(rows))


if __name__ == "__main__":
    main()
