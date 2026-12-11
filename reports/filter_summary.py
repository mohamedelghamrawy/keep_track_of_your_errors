import json
from pathlib import Path

import click
import numpy as np
import pandas as pd

from profile_summary import format_runtime
from utils import DILITHIUM_K, DILITHIUM_N, RESULTS_DIR


METRICS = ["SR [%]", "Recovery [%]", "Runtime [min:sec]"]
FILTER_ORDER = ("random", "entropy", "info_gain")


def format_value(value, spec):
    return "--" if pd.isna(value) else format(value, spec)


def summarize_filter_attack(result):
    params = result["base_params"]
    target = DILITHIUM_K * DILITHIUM_N
    rows = []
    for index, run in enumerate(result["runs"]):
        for filter_type in params.get("filter_types", ["info_gain"]):
            metrics = run["attack"][filter_type]
            correct = dict(metrics["correct"])
            times = dict(metrics["time"])
            ram = dict(metrics.get("max_ram_gb", []))
            for percentage in params["filters"]:
                recovered = correct.get(percentage)
                rows.append({
                    "Run": index,
                    "Filter": filter_type,
                    "Keep": percentage / 100,
                    "SR [%]": np.nan if recovered is None else 100 * (recovered == target),
                    "Recovery [%]": np.nan if recovered is None else 100 * recovered / target,
                    "Runtime [min:sec]": times.get(percentage, np.nan),
                    "RAM [GB]": ram.get(percentage, np.nan),
                })

    data = pd.DataFrame(rows)
    grouped = data.groupby(["Filter", "Keep"], sort=False)
    counts = grouped[METRICS].count()
    summary = grouped[METRICS].mean().where(counts == len(result["runs"]))
    return data, summary


def latex_rows(data, summary):
    peaks = data.pivot(index=["Run", "Keep"], columns="Filter", values="RAM [GB]")
    per_key = peaks.max(axis=1, skipna=False)
    grouped = per_key.groupby(level="Keep")
    shared_ram = grouped.mean().where(grouped.count() == data["Run"].nunique())
    rows = []
    filter_types = [t for t in FILTER_ORDER if t in summary.index.get_level_values("Filter")]
    for keep in summary.index.get_level_values("Keep").unique():
        cells = [f"{keep:.2f}", format_value(shared_ram.loc[keep], ".2f")]
        for filter_type in filter_types:
            for metric in METRICS:
                value = summary.loc[(filter_type, keep), metric]
                if metric == "Runtime [min:sec]":
                    cells.append(format_runtime(value))
                else:
                    fmt = ".0f" if metric == "SR [%]" else ".2f"
                    cells.append(format_value(value, fmt))
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows) + "\n"


@click.command()
@click.argument("files", nargs=-1, type=click.Path(path_type=Path))
def main(files):
    files = files or sorted(RESULTS_DIR.glob("paper_filter_attack_*.json"))
    for path in files:
        result = json.loads(path.read_text())
        data, summary = summarize_filter_attack(result)
        click.echo(latex_rows(data, summary), nl=False)


if __name__ == "__main__":
    main()
