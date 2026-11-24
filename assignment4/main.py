"""Rebuild all experiments and figures from the instructor's CSV and split specification."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from shutil import copy2

import ablations
import classify
import regress
from workflow import ROOT, run

INPUTS = ("heart_cleveland.csv", "splits.json")


def prepare(source):
    source = source.resolve()
    missing = [name for name in INPUTS if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing from {source}: {', '.join(missing)}")
    local = ROOT / "assignment4-data"
    local.mkdir(exist_ok=True)
    for name in INPUTS:
        target = local / name
        if (source / name).resolve() != target.resolve():
            copy2(source / name, target)
    with (local / "heart_cleveland.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        header = reader.fieldnames
    spec = json.loads((local / "splits.json").read_text(encoding="utf-8"))["cleveland"]
    ids = set(range(len(rows)))
    if spec["n"] != len(rows) or sorted(i for fold in spec["folds"] for i in fold) != sorted(ids):
        raise ValueError("Course folds must cover each source row exactly once.")
    for task in ("Test_A", "Test_B"):
        directory = ROOT / "Dataset" / task
        directory.mkdir(parents=True, exist_ok=True)
        task_rows = [dict(row, num=int(int(row["num"]) > 0)) for row in rows] if task == "Test_A" else rows
        with (directory / f"{task}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(task_rows)
        for number, fold in enumerate(spec["folds"], start=1):
            folder = directory / f"Fold_{number}"
            folder.mkdir(exist_ok=True)
            test = set(fold)
            for name, indices in (("train", ids - test), ("test", test)):
                with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["row_id", *header])
                    writer.writeheader()
                    writer.writerows(dict(row_id=i, **task_rows[i]) for i in sorted(indices))
        (ROOT / "Baseline" / "Result" / task).mkdir(parents=True, exist_ok=True)
    run("Preprocess/Data_Imputation.py")
    run("Preprocess/Normalization.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "assignment4-data",
                        help="Directory with heart_cleveland.csv and splits.json")
    parser.add_argument("--figures-only", action="store_true",
                        help="Rebuild figures and final tables from a completed run")
    args = parser.parse_args()
    if not args.figures_only:
        prepare(args.data_dir)
        with ThreadPoolExecutor(max_workers=3) as executor:
            tasks = [executor.submit(task) for task in (
                lambda: run("Baseline/reproduce.py"), classify.main, regress.main,
            )]
            for task in tasks:
                task.result()
        ablations.main()
        run("report_experiments.py")
    from render_results import main as render
    render(recompute_scans=not args.figures_only)


if __name__ == "__main__":
    main()
