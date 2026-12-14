"""Проверка снимков и сравнение CSV независимого запуска."""

import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import floor, isclose, isfinite
from pathlib import Path
from random import Random


EXACT_FIELDS = ("seed", "removed_edges", "components")
TOLERANCES = {
    "center_x_m": 1e-8, "center_y_m": 1e-8, "removed_length_m": 1e-7,
    "q": 1e-12, "s1": 1e-12, "s2": 1e-12, "removed_length_fraction": 1e-12,
}
CSV_FIELDS = {
    "district", "scenario", "run", "q_requested", *EXACT_FIELDS, *TOLERANCES,
}


def verify_hash(path, expected):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, ожидалось {expected}")


def verify_inputs(manifest, source, data, config=None):
    verify_hash(config or source / "configs/experiment.toml", manifest["config_sha256"])
    for key, path in {
        "runner": "scripts/run_experiments.py",
        "simulation": "src/road_percolation/simulation.py",
    }.items():
        verify_hash(source / path, manifest["source_sha256"][key])
    for slug, district in manifest["districts"].items():
        verify_hash(data / "raw" / district["boundary"], district["boundary_sha256"])
        verify_hash(data / "processed" / district["graph"], district["graph_sha256"])
        verify_hash(data / "processed" / f"{slug}_metadata.json", district["metadata_sha256"])


def read_table(path, slug, scenario, manifest, seeds):
    district = manifest["districts"][slug]
    n0, m0 = district["nodes"], district["edges"]
    budgets = {Fraction(str(q)): floor(Fraction(str(q)) * m0) for q in manifest["q_requested"]}
    expected = {(run, q) for run in seeds for q in budgets}
    records = {}
    centers = {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        if len(header) != len(CSV_FIELDS) or set(header) != CSV_FIELDS:
            raise ValueError(f"{path}: неожиданные столбцы")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: неверное число полей")
            run, requested = int(row["run"]), Fraction(row["q_requested"])
            key = (run, requested)
            if key not in expected or key in records or (row["district"], row["scenario"]) != (slug, scenario):
                raise ValueError(f"{path}:{reader.line_num}: неожиданный или повторяющийся ключ {key}")
            values = {name: int(row[name]) for name in EXACT_FIELDS}
            for name in TOLERANCES:
                value = row[name]
                values[name] = (
                    None if name.startswith("center_") and scenario == "random" and value == ""
                    else float(value)
                )
            if any(value is not None and not isfinite(value) for value in values.values()):
                raise ValueError(f"{path}:{reader.line_num}: нечисловое или бесконечное значение")
            center = values["center_x_m"], values["center_y_m"]
            count = budgets[requested]
            if (
                values["seed"] != seeds[run]
                or values["removed_edges"] != count
                or not isclose(values["q"], count / m0, rel_tol=0, abs_tol=TOLERANCES["q"])
                or not 1 <= values["components"] <= n0
                or not 0 <= values["s2"] <= values["s1"] <= 1
                or not 0 <= values["removed_length_fraction"] <= 1
                or not isclose(
                    values["removed_length_m"],
                    values["removed_length_fraction"] * district["total_length_m"],
                    rel_tol=1e-12, abs_tol=TOLERANCES["removed_length_m"],
                )
                or (scenario == "random" and center != (None, None))
                or centers.setdefault(run, center) != center
            ):
                raise ValueError(f"{path}:{reader.line_num}: неверные параметры или метрики {key}")
            records[key] = values
    if records.keys() != expected or len(records) != manifest["tables"][path.name]["rows"]:
        raise ValueError(f"{path}: неполная сетка реализаций и долей")
    return records


def compare_tables(manifest, reference, rerun):
    experiment = manifest["config"]["experiment"]
    master = Random(experiment["master_seed"])
    prefix = "pilot" if manifest["mode"] == "pilot" else "runs"
    results = {}
    for district in manifest["config"]["districts"]:
        slug = district["slug"]
        for scenario in experiment["scenarios"]:
            filename = f"{prefix}_{slug}_{scenario}.csv"
            seeds = {run: master.getrandbits(64) for run in range(1, manifest["repetitions"] + 1)}
            old, new = reference / filename, rerun / filename
            verify_hash(old, manifest["tables"][filename]["sha256"])
            expected = read_table(old, slug, scenario, manifest, seeds)
            observed = read_table(new, slug, scenario, manifest, seeds)
            for key, values in expected.items():
                for field, a in values.items():
                    b = observed[key][field]
                    if a == b or (field in TOLERANCES and a is not None and b is not None
                                  and isclose(a, b, rel_tol=0, abs_tol=TOLERANCES[field])):
                        continue
                    raise ValueError(f"{filename}, {key}, {field}: эталон {a}, повтор {b}")
            results[filename] = (
                "побайтовое совпадение" if old.read_bytes() == new.read_bytes()
                else "численное совпадение при разных байтах"
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--rerun", type=Path)
    args = parser.parse_args()
    if (args.reference is None) != (args.rerun is None):
        parser.error("--reference и --rerun указываются вместе")
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        verify_inputs(manifest, args.source, args.data, args.config)
        print("SHA-256 входных файлов и исходного кода совпали.")
        if args.reference is not None:
            for filename, result in compare_tables(manifest, args.reference, args.rerun).items():
                print(f"{filename}: {result}")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
