#!/usr/bin/env python3
"""Simple 1D contact-correction plots near the third Yukawa resonance."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
VENV_DIR = REPO_ROOT / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".matplotlib-cache"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement

BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "contact_ratio_1d"
VELOCITIES = (
    (0.2, "R_v0p2", r"$v=0.2$", "#1b9e77"),
    (1.0e-2, "R_v1em2", r"$v=10^{-2}$", "#d95f02"),
    (1.0e-3, "R_v1em3", r"$v=10^{-3}$", "#7570b3"),
    (1.0e-4, "R_v1em4", r"$v=10^{-4}$", "#e7298a"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        text = value.strip()
        if text in {"true", "false"}:
            parsed: Any = text == "true"
        else:
            try:
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = text
        data[key.strip()] = parsed
    return data


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_params(alpha: float, metadata: dict[str, Any]) -> ModelParams:
    mass = float(metadata["M"])
    return ModelParams(
        M=mass,
        mphi=float(metadata["mphi"]),
        kappa=mass * math.sqrt(4.0 * math.pi * alpha),
        lambda_h=0.1,
        lambda_m=1.0,
        lambda_3=0.0,
        mu=float(metadata["mu"]),
    )


def ratio_from_params(params: ModelParams, velocity: float, u_override: complex) -> float:
    result = full_enhancement(params, velocity, u_override=u_override)
    return float(result.S_full / result.S_standard)


def alpha_grid(metadata: dict[str, Any]) -> np.ndarray:
    alpha_left = float(metadata["alpha_left"])
    alpha_peak = float(metadata["alpha_peak"])
    alpha_right = float(metadata["alpha_right"])
    coarse = np.linspace(alpha_left - 0.002, alpha_right + 0.002, 181)
    dense_peak = np.linspace(alpha_peak - 0.0015, alpha_peak + 0.0015, 700)
    dense_band = np.linspace(alpha_left - 0.0004, alpha_right + 0.0004, 500)
    grid = np.unique(np.concatenate([coarse, dense_peak, dense_band]))
    return np.sort(grid.astype(float))


def re_u_grid(metadata: dict[str, Any]) -> np.ndarray:
    benchmark = float(metadata["uhat_re"])
    coarse = np.linspace(-20.0, 20.0, 401)
    refined = np.linspace(benchmark - 2.0, benchmark + 2.0, 241)
    zero_refined = np.linspace(-2.0, 2.0, 241)
    grid = np.unique(np.concatenate([coarse, refined, zero_refined, np.array([0.0, benchmark])]))
    return np.sort(grid.astype(float))


def im_u_grid(metadata: dict[str, Any]) -> np.ndarray:
    benchmark = float(metadata["uhat_im"])
    grid = np.logspace(np.log10(0.1 * benchmark), np.log10(10.0 * benchmark), 121)
    grid = np.unique(np.concatenate([grid, np.array([benchmark])]))
    return np.sort(grid.astype(float))


def compute_alpha_rows(metadata: dict[str, Any]) -> list[dict[str, float]]:
    u_override = complex(float(metadata["Re_u"]), float(metadata["Im_u"]))
    rows: list[dict[str, float]] = []
    for alpha in alpha_grid(metadata):
        params = build_params(float(alpha), metadata)
        row: dict[str, float] = {"alpha": float(alpha), "eta": float(alpha) / float(metadata["rho"])}
        for velocity, field, _, _ in VELOCITIES:
            try:
                row[field] = ratio_from_params(params, velocity, u_override)
            except Exception:
                row[field] = float("nan")
        rows.append(row)
    return rows


def compute_re_u_rows(metadata: dict[str, Any]) -> list[dict[str, float]]:
    alpha_peak = float(metadata["alpha_peak"])
    params = build_params(alpha_peak, metadata)
    mass = float(metadata["M"])
    im_u = float(metadata["Im_u"])
    rows: list[dict[str, float]] = []
    for uhat_re in re_u_grid(metadata):
        re_u = float(uhat_re) / (mass**2)
        u_override = complex(re_u, im_u)
        row: dict[str, float] = {"uhat_re": float(uhat_re), "re_u_GeV_m2": re_u}
        for velocity, field, _, _ in VELOCITIES:
            try:
                row[field] = ratio_from_params(params, velocity, u_override)
            except Exception:
                row[field] = float("nan")
        rows.append(row)
    return rows


def compute_im_u_rows(metadata: dict[str, Any]) -> list[dict[str, float]]:
    alpha_peak = float(metadata["alpha_peak"])
    params = build_params(alpha_peak, metadata)
    mass = float(metadata["M"])
    re_u = float(metadata["Re_u"])
    rows: list[dict[str, float]] = []
    for uhat_im in im_u_grid(metadata):
        im_u = -float(uhat_im) / (mass**2)
        u_override = complex(re_u, im_u)
        row: dict[str, float] = {"uhat_im": float(uhat_im), "im_u_GeV_m2": im_u}
        for velocity, field, _, _ in VELOCITIES:
            try:
                row[field] = ratio_from_params(params, velocity, u_override)
            except Exception:
                row[field] = float("nan")
        rows.append(row)
    return rows


def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def segmented_plot(ax: plt.Axes, x: np.ndarray, y: np.ndarray, *, label: str, color: str) -> None:
    finite = np.isfinite(x) & np.isfinite(y) & (y > 0.0)
    start = None
    first_segment = True
    for idx, ok in enumerate(finite):
        if ok and start is None:
            start = idx
        if (not ok or idx == len(finite) - 1) and start is not None:
            stop = idx + 1 if ok and idx == len(finite) - 1 else idx
            ax.plot(x[start:stop], y[start:stop], color=color, label=label if first_segment else None)
            first_segment = False
            start = None


def y_limits_from_rows(rows: list[dict[str, float]]) -> tuple[float, float]:
    values: list[float] = []
    for _, field, _, _ in VELOCITIES:
        for row in rows:
            value = float(row[field])
            if np.isfinite(value) and value > 0.0:
                values.append(value)
    array = np.asarray(values, dtype=float)
    ymin = float(np.min(array))
    ymax = float(np.max(array))
    return ymin / 1.12, ymax * 1.12


def add_common_legend(ax: plt.Axes, *, loc: str, bbox_to_anchor: tuple[float, float] | None = None) -> None:
    ax.legend(
        loc=loc,
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="0.78",
        bbox_to_anchor=bbox_to_anchor,
    )


def plot_alpha_panel(
    rows: list[dict[str, float]],
    *,
    metadata: dict[str, Any],
    out_pdf: Path,
    out_png: Path,
) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    x = np.asarray([float(row["alpha"]) for row in rows], dtype=float)
    for _, field, label, color in VELOCITIES:
        y = np.asarray([float(row[field]) for row in rows], dtype=float)
        segmented_plot(ax, x, y, label=label, color=color)
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$S_{\rm full}/S$")
    ax.set_yscale("log")
    ymin, ymax = y_limits_from_rows(rows)
    ax.set_ylim(ymin, ymax)
    ax.axhline(1.0, color="0.35", linestyle="--", linewidth=0.9, zorder=0)
    ax.axvline(float(metadata["alpha_left"]), color="0.45", linestyle="--", linewidth=1.05, alpha=0.9, zorder=0)
    ax.axvline(float(metadata["alpha_peak"]), color="0.45", linestyle="-", linewidth=1.1, alpha=0.9, zorder=0)
    ax.axvline(float(metadata["alpha_right"]), color="0.45", linestyle="--", linewidth=1.05, alpha=0.9, zorder=0)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    add_common_legend(ax, loc="lower left")

    annotation = (
        rf"$\alpha_{{\rm left}}={float(metadata['alpha_left']):.6f}$" "\n"
        rf"$\alpha_{{\rm peak}}={float(metadata['alpha_peak']):.6f}$" "\n"
        rf"$\alpha_{{\rm right}}={float(metadata['alpha_right']):.6f}$"
    )
    ax.text(
        0.25,
        0.965,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        bbox={"facecolor": "white", "edgecolor": "0.78", "alpha": 0.9, "pad": 3.0},
    )

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ticks = ax.get_xticks()
    ax_top.set_xticks(ticks)
    ax_top.set_xticklabels([f"{tick / float(metadata['rho']):.2f}" if np.isfinite(tick) else "" for tick in ticks])
    ax_top.set_xlabel(r"$\eta=\alpha/\rho$")

    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_re_u_panel(
    rows: list[dict[str, float]],
    *,
    metadata: dict[str, Any],
    out_pdf: Path,
    out_png: Path,
) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    x = np.asarray([float(row["uhat_re"]) for row in rows], dtype=float)
    for _, field, label, color in VELOCITIES:
        y = np.asarray([float(row[field]) for row in rows], dtype=float)
        segmented_plot(ax, x, y, label=label, color=color)
    ax.set_xlabel(r"$\widehat{u}_{\rm re}=M^2\,{\rm Re}\,u$")
    ax.set_ylabel(r"$S_{\rm full}/S$")
    ax.set_yscale("log")
    ymin, ymax = y_limits_from_rows(rows)
    ax.set_ylim(ymin / 1.05, ymax * 1.15)
    ax.axhline(1.0, color="0.35", linestyle="--", linewidth=0.9, zorder=0)
    ax.axvline(0.0, color="0.45", linestyle="--", linewidth=1.0, alpha=0.9, zorder=0)
    benchmark = float(metadata["uhat_re"])
    ax.axvline(benchmark, color="0.45", linestyle="-", linewidth=1.1, alpha=0.9, zorder=0)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    add_common_legend(ax, loc="lower right")
    ax.annotate(
        "benchmark:\n" + rf"$\widehat{{u}}_{{\rm re}}={benchmark:.6f}$",
        xy=(benchmark, 1.0),
        xycoords="data",
        xytext=(0.73, 0.96),
        textcoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "0.78", "alpha": 0.9, "pad": 3.0},
        arrowprops={"arrowstyle": "-", "color": "0.45", "linewidth": 0.9},
    )
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_im_u_panel(
    rows: list[dict[str, float]],
    *,
    metadata: dict[str, Any],
    out_pdf: Path,
    out_png: Path,
) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    x = np.asarray([float(row["uhat_im"]) for row in rows], dtype=float)
    for _, field, label, color in VELOCITIES:
        y = np.asarray([float(row[field]) for row in rows], dtype=float)
        segmented_plot(ax, x, y, label=label, color=color)
    ax.set_xlabel(r"$\widehat{u}_{\rm im}=M^2(-{\rm Im}\,u)$")
    ax.set_ylabel(r"$S_{\rm full}/S$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ymin, ymax = y_limits_from_rows(rows)
    ax.set_ylim(ymin / 1.03, 1.02)
    ax.axhline(1.0, color="0.35", linestyle="--", linewidth=0.9, zorder=0)
    benchmark = float(metadata["uhat_im"])
    ax.axvline(benchmark, color="0.45", linestyle="-", linewidth=1.1, alpha=0.9, zorder=0)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    add_common_legend(ax, loc="upper right")
    ax.text(
        0.04,
        0.12,
        "benchmark:\n" + rf"$\widehat{{u}}_{{\rm im}}={benchmark:.7f}$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "0.78", "alpha": 0.9, "pad": 3.0},
    )
    fig.savefig(out_pdf, dpi=220, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    metadata = load_simple_yaml(args.benchmark_yaml)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    alpha_rows = compute_alpha_rows(metadata)
    re_u_rows = compute_re_u_rows(metadata)
    im_u_rows = compute_im_u_rows(metadata)

    save_csv(
        args.output_dir / "ratio_vs_alpha.csv",
        ["alpha", "eta", "R_v0p2", "R_v1em2", "R_v1em3", "R_v1em4"],
        alpha_rows,
    )
    save_csv(
        args.output_dir / "ratio_vs_re_u.csv",
        ["uhat_re", "re_u_GeV_m2", "R_v0p2", "R_v1em2", "R_v1em3", "R_v1em4"],
        re_u_rows,
    )
    save_csv(
        args.output_dir / "ratio_vs_im_u.csv",
        ["uhat_im", "im_u_GeV_m2", "R_v0p2", "R_v1em2", "R_v1em3", "R_v1em4"],
        im_u_rows,
    )

    plot_alpha_panel(
        alpha_rows,
        metadata=metadata,
        out_pdf=args.output_dir / "ratio_vs_alpha.pdf",
        out_png=args.output_dir / "ratio_vs_alpha.png",
    )
    plot_re_u_panel(
        re_u_rows,
        metadata=metadata,
        out_pdf=args.output_dir / "ratio_vs_re_u.pdf",
        out_png=args.output_dir / "ratio_vs_re_u.png",
    )
    plot_im_u_panel(
        im_u_rows,
        metadata=metadata,
        out_pdf=args.output_dir / "ratio_vs_im_u.pdf",
        out_png=args.output_dir / "ratio_vs_im_u.png",
    )

    print("Reused functions: simp.sommerfeld.full_enhancement via S_full/S_standard")
    print(f"wrote {args.output_dir / 'ratio_vs_alpha.csv'}")
    print(f"wrote {args.output_dir / 'ratio_vs_alpha.pdf'}")
    print(f"wrote {args.output_dir / 'ratio_vs_alpha.png'}")
    print(f"wrote {args.output_dir / 'ratio_vs_re_u.csv'}")
    print(f"wrote {args.output_dir / 'ratio_vs_re_u.pdf'}")
    print(f"wrote {args.output_dir / 'ratio_vs_re_u.png'}")
    print(f"wrote {args.output_dir / 'ratio_vs_im_u.csv'}")
    print(f"wrote {args.output_dir / 'ratio_vs_im_u.pdf'}")
    print(f"wrote {args.output_dir / 'ratio_vs_im_u.png'}")


if __name__ == "__main__":
    main()
