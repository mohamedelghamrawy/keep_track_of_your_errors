import json

import pandas as pd

from utils import DILITHIUM_BETA, DILITHIUM_GAMMA_2, DILITHIUM_N, RESULTS_DIR, first_success, signature_count_at


def print_summary_attack(result_file, verbose=False):
    result = json.loads((RESULTS_DIR / result_file).read_text())
    solvers = ["LinReg", "BP-Ineq"]
    rows = []
    for run in result["runs"]:
        row = {}
        for solver in solvers:
            relations_needed = first_success(run, solver)
            row[solver] = relations_needed
            row[f"{solver} Signatures"] = signature_count_at(run, relations_needed)
        rows.append(row)

    data = pd.DataFrame(rows)
    data["Ratio"] = data["LinReg"] / data["BP-Ineq"]
    data["Difference"] = data["LinReg"] - data["BP-Ineq"]
    summary = data.agg(["min", "mean", "max"]).T

    print("Filename: ", result_file)

    if verbose:
        print(data)
    
    print(summary)
    print("\n\n\n")


def print_summary_cilwe(result_file, verbose=False):
    """Used in: caption of fig:cilwe_q_tau_49_and_60"""
    result = json.loads((RESULTS_DIR / result_file).read_text())
    rows = []
    for run_number, run in enumerate(result["runs"]):
        required_relations = run["required_relations"]
        cauchy_relations = dict(required_relations["CauchyReg"])
        for q, bp_relations in required_relations["BP-CILWE"]:
            rows.append({
                "Run": run_number,
                "q": q,
                "BP-CILWE": bp_relations,
                "CauchyReg": cauchy_relations[q],
            })

            if cauchy_relations[q] is None:
                print(f"Cauchy failed: {q=}, {run_number=} {result_file=}")
            if dict(required_relations["BP-CILWE"])[q] is None:
                print(f"BP failed: {q=}, {run_number=} {result_file=}")

    data = pd.DataFrame(rows)
    summary = data.groupby("q")[["BP-CILWE", "CauchyReg"]].agg(["min", "mean", "max"])
    summary[("Improvement Factor", "mean / mean")] = (summary[("CauchyReg", "mean")] / summary[("BP-CILWE", "mean")])

    print("Filename: ", result_file)

    if verbose:
        print(data)

    print(summary)
    print("\n\n\n")


def print_summary_ilwe():
    for a_width in (1, 5):
        rows = []
        for error_width in (78, 120, 196, 1000, 2000, 5000):
            result = json.loads((RESULTS_DIR / f"paper_ilwe_tau_256_secret_bootle_table3_a_uniform_{a_width}_e_uniform_{error_width}.json").read_text())
            run_relations = pd.DataFrame([
                {
                    "BP": first_success(run, "BP-ILWE", DILITHIUM_N),
                    "OLS": first_success(run, "LinReg", DILITHIUM_N),
                }
                for run in result["runs"]
            ])
            bp_relations_mean = run_relations["BP"].mean(skipna=False)
            ols_relations_mean = run_relations["OLS"].mean(skipna=False)
            rows.append({
                "Error Width": error_width,
                "BP Min": run_relations["BP"].min(),
                "BP Mean": bp_relations_mean,
                "BP Max": run_relations["BP"].max(),
                "OLS Min": run_relations["OLS"].min(),
                "OLS Mean": ols_relations_mean,
                "OLS Max": run_relations["OLS"].max(),
                "BP Improvement (OLS / BP)": ols_relations_mean / bp_relations_mean,
            })

        print(f"a = uniform {a_width}")
        print(pd.DataFrame(rows).set_index("Error Width").to_string())
        print("\n")


def print_relation_probability():
    probability = (
        DILITHIUM_N
        * 1 / 44 # Only w_1=0 is informative
        * (2 * DILITHIUM_BETA) / (2 * DILITHIUM_GAMMA_2 + 1) # Only small r_tilde is informative
    )
    print(f"Probability of extracting one relation from a signature per subkey: {probability:.6f} ({probability:.4%})\n")


def main():
    print_relation_probability()

    print_summary_attack("paper_attack_q_1_00.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_95.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_90.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_85.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_80.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_75.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_70.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_65.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_60.json", verbose=True)
    # print_summary_attack("paper_attack_q_0_55.json", verbose=True)
    
    print_summary_cilwe("paper_cilwe_q_tau_39.json", verbose=True)
    # print_summary_cilwe("paper_cilwe_q_tau_49.json", verbose=True)
    # print_summary_cilwe("paper_cilwe_q_tau_60.json", verbose=True)

    print_summary_ilwe()

if __name__ == "__main__":
    main()
