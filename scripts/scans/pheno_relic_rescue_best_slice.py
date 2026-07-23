#!/usr/bin/env python3
"""Recompute the best relic-rescue slice and regenerate its class/contour plots."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


_HERE = Path(__file__).resolve()
REPO_ROOT = (
    _HERE.parents[2]
    if _HERE.parent.name in {"checks", "scans", "figures"}
    else _HERE.parents[1]
)
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"

if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "scans"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import pheno_relic_rescue_scan as rescue


TARGET_M = 3000.0
TARGET_LAMBDA_H = 4.0 * math.pi
TARGET_LAMBDA_M = 1.0
TARGET_N = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def build_groups() -> list[dict[str, object]]:
    groups: list[dict[str, object]] = []
    for group in rescue.build_groups(pilot=True):
        if not math.isclose(float(group["M"]), TARGET_M):
            continue
        if not math.isclose(float(group["lambda_m"]), TARGET_LAMBDA_M):
            continue
        if int(group["n"]) != TARGET_N:
            continue
        updated = dict(group)
        updated["_lambda_h_values"] = [TARGET_LAMBDA_H]
        groups.append(updated)
    return groups


def write_rows(rows: list[dict[str, object]]) -> None:
    rescue.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with rescue.OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rescue.FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in rescue.FIELDNAMES})


def main() -> None:
    args = parse_args()
    groups = build_groups()
    print(f"targeted best-slice groups: {len(groups)}", flush=True)

    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(rescue.solve_group, group) for group in groups]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            if index == 1 or index % 25 == 0 or index == len(futures):
                print(f"completed {index}/{len(futures)} groups", flush=True)

    rows.sort(key=lambda row: (float(row["r"]), float(row["delta"])))
    write_rows(rows)

    loaded = rescue.current_rows(rescue.load_rows(), pilot=True)
    rescue.write_summary(loaded)
    rescue.FIG_DIR.mkdir(parents=True, exist_ok=True)
    rescue.plot_slice(loaded, TARGET_M, TARGET_LAMBDA_H, TARGET_LAMBDA_M, TARGET_N)

    success_rows = [row for row in loaded if bool(row["success"])]
    print(f"successful rows: {len(success_rows)} / {len(loaded)}")
    print(f"wrote {rescue.OUT_CSV}")
    print(f"wrote {rescue.SUMMARY_FILE}")
    print(
        "wrote "
        f"{rescue.FIG_DIR / 'rescue_contours_M3000_lh4pi_lm1_n3.pdf'}"
    )
    print(
        "wrote "
        f"{rescue.FIG_DIR / 'rescue_classes_M3000_lh4pi_lm1_n3.pdf'}"
    )


if __name__ == "__main__":
    main()
