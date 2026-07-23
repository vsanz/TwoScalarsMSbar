#!/usr/bin/env python3
"""Plot target-relic contour shifts versus alpha and Re u."""

from __future__ import annotations

import argparse
import ast
import csv
import os
import sys
from pathlib import Path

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
from matplotlib.ticker import MaxNLocator

DEFAULT_INPUT_DIR = REPO_ROOT / "outputs" / "relic_contours"
BENCHMARK_YAML = REPO_ROOT / "outputs" / "pheno_1d_scan" / "benchmark.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--benchmark-yaml", type=Path, default=BENCHMARK_YAML)
    parser.add_argument("--suffix", default="_full", help="Input/output suffix such as '_full' or ''.")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, float]:
    data: dict[str, float] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split(":", 1)
        try:
            data[key.strip()] = float(ast.literal_eval(value.strip()))
        except Exception:
            continue
    return data


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows


def numeric(rows: list[dict[str, str]], field: str) -> np.ndarray:
    return np.asarray([float(row[field]) if row[field] not in {"", "nan"} else np.nan for row in rows], dtype=float)


def valid_mask(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([row["status_standard"] == "ok" and row["status_full"] == "ok" for row in rows], dtype=bool)


def sort_rows(rows: list[dict[str, str]], field: str) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: float(row[field]))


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


def segmented(ax: plt.Axes, x: np.ndarray, y: np.ndarray, mask: np.ndarray, *, label: str, color: str, linestyle: str) -> None:
    finite = np.isfinite(x) & np.isfinite(y) & mask
    start = None
    first = True
    for idx, ok in enumerate(finite):
        if ok and start is None:
            start = idx
        if (not ok or idx == len(finite) - 1) and start is not None:
            stop = idx + 1 if ok and idx == len(finite) - 1 else idx
            ax.plot(x[start:stop], y[start:stop], color=color, linestyle=linestyle, label=label if first else None)
            first = False
            start = None


def maybe_log_y(*arrays: np.ndarray) -> bool:
    finite_parts = [arr[np.isfinite(arr) & (arr > 0.0)] for arr in arrays]
    finite = np.concatenate([part for part in finite_parts if part.size > 0]) if any(part.size > 0 for part in finite_parts) else np.array([])
    if finite.size < 2:
        return False
    return float(np.max(finite) / np.min(finite)) > 40.0


def reference_box(ax: plt.Axes, text: str, *, x: float, y: float, ha: str = "left") -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=8.5,
        ha=ha,
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.78", "alpha": 0.95},
    )


def ratio_ylim(ratio: np.ndarray) -> tuple[float, float]:
    finite = ratio[np.isfinite(ratio)]
    if finite.size == 0:
        return (0.9, 1.1)
    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    half_span = max(abs(max_val - 1.0), abs(1.0 - min_val)) * 1.05
    lower = max(0.0, 1.0 - half_span)
    upper = 1.0 + half_span
    return lower, upper


def draw_points(ax: plt.Axes, x: np.ndarray, y: np.ndarray, mask: np.ndarray, *, color: str) -> None:
    finite = np.isfinite(x) & np.isfinite(y) & mask
    ax.plot(x[finite], y[finite], linestyle="None", marker="o", markersize=2.1, color=color, markeredgewidth=0.0, zorder=3)


def plot_alpha(rows: list[dict[str, str]], metadata: dict[str, float], out_base: Path) -> None:
    configure_matplotlib()
    rows = sort_rows(rows, "alpha")
    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(8.1, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 0.65]},
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.11, hspace=0.08)
    mask = valid_mask(rows)
    alpha = numeric(rows, "alpha")
    scale = 1.0e5
    u_standard = scale * numeric(rows, "uhat_im_standard_target")
    u_full = scale * numeric(rows, "uhat_im_full_target")
    ratio = numeric(rows, "ratio_full_to_standard")

    segmented(ax_top, alpha, u_standard, mask, label="standard target", color="#1b9e77", linestyle="--")
    segmented(ax_top, alpha, u_full, mask, label="full target", color="#d95f02", linestyle="-")
    draw_points(ax_top, alpha, u_standard, mask, color="#1b9e77")
    draw_points(ax_top, alpha, u_full, mask, color="#d95f02")
    ax_top.set_ylabel(r"$10^{5}\,\widehat u_{\rm im}$ for $\Omega_\chi h^2=0.12$")
    if maybe_log_y(u_standard, u_full):
        ax_top.set_yscale("log")
    ax_top.grid(True, which="both", linestyle=":", alpha=0.32)
    ax_top.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.78")
    ax_top.yaxis.set_major_locator(MaxNLocator(nbins=6))

    segmented(ax_bottom, alpha, ratio, mask, label="full/standard", color="#6a3d9a", linestyle="-")
    draw_points(ax_bottom, alpha, ratio, mask, color="#6a3d9a")
    ax_bottom.axhline(1.0, color="0.35", linestyle="--", linewidth=1.0)
    ax_bottom.set_ylabel(r"$\widehat u_{{\rm im,full}}/\widehat u_{{\rm im,std}}$")
    ax_bottom.set_xlabel(r"$\alpha$")
    ax_bottom.grid(True, which="both", linestyle=":", alpha=0.32)
    ax_bottom.set_ylim(*ratio_ylim(ratio))
    ax_bottom.yaxis.set_major_locator(MaxNLocator(nbins=5))

    for axis in (ax_top, ax_bottom):
        for field, style in (("alpha_left", ":"), ("alpha_peak", "-"), ("alpha_right", ":")):
            if field in metadata:
                axis.axvline(float(metadata[field]), color="0.45", linestyle=style, linewidth=1.0, alpha=0.9, zorder=0)

    reference_box(
        ax_top,
        "\n".join(
            [
                rf"$\alpha_{{\rm left}}={float(metadata['alpha_left']):.6f}$",
                rf"$\alpha_{{\rm peak}}={float(metadata['alpha_peak']):.6f}$",
                rf"$\alpha_{{\rm right}}={float(metadata['alpha_right']):.6f}$",
            ]
        ),
        x=0.985,
        y=0.965,
        ha="right",
    )

    fig.savefig(out_base.with_suffix(".pdf"), dpi=240)
    fig.savefig(out_base.with_suffix(".png"), dpi=240)
    plt.close(fig)


def plot_re_u(rows: list[dict[str, str]], metadata: dict[str, float], out_base: Path) -> None:
    configure_matplotlib()
    rows = sort_rows(rows, "uhat_re")
    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(8.1, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 0.65]},
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.11, hspace=0.08)
    mask = valid_mask(rows)
    uhat_re = numeric(rows, "uhat_re")
    scale = 1.0e4
    u_standard = scale * numeric(rows, "uhat_im_standard_target")
    u_full = scale * numeric(rows, "uhat_im_full_target")
    ratio = numeric(rows, "ratio_full_to_standard")

    segmented(ax_top, uhat_re, u_standard, mask, label="standard target", color="#1b9e77", linestyle="--")
    segmented(ax_top, uhat_re, u_full, mask, label="full target", color="#d95f02", linestyle="-")
    draw_points(ax_top, uhat_re, u_standard, mask, color="#1b9e77")
    draw_points(ax_top, uhat_re, u_full, mask, color="#d95f02")
    ax_top.set_ylabel(r"$10^{4}\,\widehat u_{\rm im}$ for $\Omega_\chi h^2=0.12$")
    if maybe_log_y(u_standard, u_full):
        ax_top.set_yscale("log")
    ax_top.grid(True, which="both", linestyle=":", alpha=0.32)
    ax_top.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.78")
    ax_top.yaxis.set_major_locator(MaxNLocator(nbins=6))

    segmented(ax_bottom, uhat_re, ratio, mask, label="full/standard", color="#6a3d9a", linestyle="-")
    draw_points(ax_bottom, uhat_re, ratio, mask, color="#6a3d9a")
    ax_bottom.axhline(1.0, color="0.35", linestyle="--", linewidth=1.0)
    ax_bottom.set_ylabel(r"$\widehat u_{{\rm im,full}}/\widehat u_{{\rm im,std}}$")
    ax_bottom.set_xlabel(r"$\widehat u_{\rm re}=M^2\,{\rm Re}\,u$")
    ax_bottom.grid(True, which="both", linestyle=":", alpha=0.32)
    ax_bottom.set_ylim(*ratio_ylim(ratio))
    ax_bottom.yaxis.set_major_locator(MaxNLocator(nbins=5))

    benchmark = float(metadata.get("uhat_re", 0.0))
    for axis in (ax_top, ax_bottom):
        axis.axvline(0.0, color="0.72", linestyle=":", linewidth=1.0, alpha=1.0, zorder=0)
        axis.axvline(benchmark, color="0.28", linestyle="-", linewidth=1.15, alpha=1.0, zorder=0)
    reference_box(ax_top, rf"benchmark $\widehat u_{{\rm re}}=0.533$", x=0.975, y=0.965, ha="right")

    fig.savefig(out_base.with_suffix(".pdf"), dpi=240)
    fig.savefig(out_base.with_suffix(".png"), dpi=240)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    metadata = load_yaml(args.benchmark_yaml)
    alpha_rows = load_rows(args.input_dir / f"relic_target_vs_alpha{args.suffix}.csv")
    re_u_rows = load_rows(args.input_dir / f"relic_target_vs_re_u{args.suffix}.csv")
    plot_alpha(alpha_rows, metadata, args.input_dir / f"relic_target_vs_alpha{args.suffix}")
    plot_re_u(re_u_rows, metadata, args.input_dir / f"relic_target_vs_re_u{args.suffix}")
    print(f"wrote {args.input_dir / f'relic_target_vs_alpha{args.suffix}.pdf'}")
    print(f"wrote {args.input_dir / f'relic_target_vs_re_u{args.suffix}.pdf'}")


if __name__ == "__main__":
    main()
