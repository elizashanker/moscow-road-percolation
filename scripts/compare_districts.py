"""Сводка районов на общей сетке бюджетов перекрытия."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean

DISTRICTS = ("khamovniki", "basmanny")
SCENARIOS = ("random", "local")
METRICS = ("q", "mean_s1", "mean_s2", "s1_lower_95", "s1_upper_95", "s2_lower_95", "s2_upper_95")


def comparison_rows(tables):
    common_grid = None
    for scenario in SCENARIOS:
        series = {}
        for district in DISTRICTS:
            path = tables / f"summary_{district}_{scenario}.csv"
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            grid = [Decimal(row["q_requested"]) for row in rows]
            if (
                not grid or any(not q.is_finite() or not 0 <= q <= 1 for q in grid)
                or len(set(grid)) != len(grid)
                or any(row["district"] != district or row["scenario"] != scenario for row in rows)
            ):
                raise ValueError(f"{path}: некорректная сетка или идентификаторы")
            if common_grid is None:
                common_grid = sorted(grid)
            elif sorted(grid) != common_grid:
                raise ValueError(f"{path}: сетка запрошенных долей отличается")
            series[district] = dict(zip(grid, rows))
        for q in common_grid:
            yield {
                "scenario": scenario, "q_requested": format(q, ".2f") if q == round(q, 2) else format(q, "f"),
                **{f"{district}_{metric}": series[district][q][metric]
                   for district in DISTRICTS for metric in METRICS},
            }


def states_by_length(trajectory, budgets):
    """Подбирает последнее наблюдение, которое укладывается в бюджет."""
    budgets = list(budgets)
    if any(not 0 <= budget <= 1 for budget in budgets) or budgets != sorted(set(budgets)):
        raise ValueError("Доли бюджета должны быть уникальны и отсортированы от 0 до 1")
    lengths = [row["removed_length_fraction"] for row in trajectory]
    if (
        not lengths or lengths[0] != 0
        or any(not 0 <= length <= 1 for length in lengths)
        or any(first > second for first, second in zip(lengths, lengths[1:]))
    ):
        raise ValueError("Закрытая длина должна не убывать, начиная с нуля")
    index = 0
    for budget in budgets:
        while index + 1 < len(lengths) and lengths[index + 1] <= budget:
            index += 1
        achieved = lengths[index]
        yield {
            "requested_length_fraction": budget,
            "achieved_length_fraction": achieved,
            "length_fraction_gap": budget - achieved,
            "q_requested": trajectory[index]["q_requested"],
            "q": trajectory[index]["q"],
            "s1": trajectory[index]["s1"],
            "s2": trajectory[index]["s2"],
        }


def compare_length(tables, manifest, budgets):
    from analyze_experiments import read_runs

    selected, summary = [], []
    for district in DISTRICTS:
        for scenario in SCENARIOS:
            path = tables / f"runs_{district}_{scenario}.csv"
            trajectories = read_runs(path, district, scenario, manifest)
            by_budget = {budget: [] for budget in budgets}
            for run, trajectory in enumerate(trajectories, start=1):
                for row in states_by_length(trajectory, budgets):
                    by_budget[row["requested_length_fraction"]].append(row)
                    selected.append(dict(district=district, scenario=scenario, run=run, **row))
            for budget, rows in by_budget.items():
                summary.append({
                    "district": district, "scenario": scenario, "requested_length_fraction": budget,
                    "repetitions": len(rows),
                    "mean_achieved_length_fraction": mean(row["achieved_length_fraction"] for row in rows),
                    "mean_length_fraction_gap": mean(row["length_fraction_gap"] for row in rows),
                    "max_length_fraction_gap": max(row["length_fraction_gap"] for row in rows),
                    "mean_s1": mean(row["s1"] for row in rows),
                    "mean_s2": mean(row["s2"] for row in rows),
                })
    return selected, summary


def main():
    from run_experiments import write_csv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path("reports/tables"))
    parser.add_argument("--output", type=Path, default=Path("reports/tables"))
    parser.add_argument("--length", action="store_true", help="сравнить полные траектории по метрам")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.length:
        manifest = json.loads((args.tables / "run_manifest.json").read_text(encoding="utf-8"))
        selected, summary = compare_length(args.tables, manifest, manifest["q_requested"])
        write_csv(args.output / "comparison_length_runs.csv", selected)
        write_csv(args.output / "comparison_length.csv", summary)
    else:
        write_csv(args.output / "comparison.csv", list(comparison_rows(args.tables)))


if __name__ == "__main__":
    main()
