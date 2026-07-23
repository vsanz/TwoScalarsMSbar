#!/usr/bin/env python3
"""Plot the relic-abundance 1D scans for alpha, Re u, and Im u."""

from __future__ import annotations

import argparse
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

DEFAULT_INPUT_DIR = REPO_ROOT / "outputs" / "relic_1d"
TARGET_OMEGA = 0.12
MODE_STYLES = (
    ("omega_tree", "tree", ":", "#4d4d4d"),
    ("omega_standard", "standard", "--", "#1b9e77"),
    ("omega_full", "full", "-", "#d95f02"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    return parser.parse_args()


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
            "lines.linewidth": 2.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(next(iter(row.values()))))
    return rows


def numeric(rows: list[dict[str, str]], field: str) -> np.ndarray:
    return np.asarray([float(row[field]) if row[field] not in {"", "nan"} else np.nan for row in rows], dtype=float)


def status_mask(rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([row["status"].startswith("ok") or row["status"] == "warn_convergence" for row in rows], dtype=bool)


def segmented_plot(ax: plt.Axes, x: np.ndarray, y: np.ndarray, mask: np.ndarray, *, label: str, color: str, linestyle: str) -> None:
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


def maybe_log_y(arrays: list[np.ndarray]) -> bool:
    finite = np.concatenate([arr[np.isfinite(arr) & (arr > 0.0)] for arr in arrays])
    if finite.size < 2:
        return False
    return float(np.max(finite) / np.min(finite)) > 40.0


def plot_panel(
    rows: list[dict[str, str]],
    *,
    x_field: str,
    xlabel: str,
    out_base: Path,
    vlines: list[tuple[float, str, str]],
    log_x: bool = False,
    top_axis_factor: float | None = None,
    show_tree: bool = True,
) -> None:
    configure_matplotlib()
    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(8.2, 6.6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 0.62]},
    )

    x = numeric(rows, x_field)
    mask = status_mask(rows)
    arrays = [numeric(rows, key) for key, _, _, _ in MODE_STYLES]
    plot_modes = MODE_STYLES if show_tree else MODE_STYLES[1:]
    for key, label, linestyle, color in plot_modes:
        y = numeric(rows, key)
        segmented_plot(ax_top, x, y, mask, label=label, color=color, linestyle=linestyle)
    if maybe_log_y([numeric(rows, key) for key, *_ in plot_modes]):
        ax_top.set_yscale("log")
    ax_top.axhline(TARGET_OMEGA, color="0.35", linestyle="--", linewidth=0.9, zorder=0)
    ax_top.set_ylabel(r"$\Omega_\chi h^2$")
    ax_top.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_top.legend(loc="best", ncol=3 if show_tree else 2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="0.78")

    ratio = numeric(rows, "omega_full_over_standard")
    segmented_plot(ax_bottom, x, ratio, mask, label=r"full/standard", color="#6a3d9a", linestyle="-")
    ax_bottom.axhline(1.0, color="0.35", linestyle="--", linewidth=0.9, zorder=0)
    ax_bottom.set_ylabel(r"$\Omega_{\rm full}/\Omega_{\rm standard}$")
    ax_bottom.set_xlabel(xlabel)
    ax_bottom.grid(True, which="both", linestyle="--", alpha=0.35)
    if maybe_log_y([ratio]):
        ax_bottom.set_yscale("log")

    if log_x:
        ax_bottom.set_xscale("log")

    for axis in (ax_top, ax_bottom):
        for xval, _, style in vlines:
            axis.axvline(xval, color="0.45", linestyle=style, linewidth=1.0, alpha=0.85, zorder=0)

    if top_axis_factor is not None:
        ax_top2 = ax_top.twiny()
        ax_top2.set_xlim(ax_top.get_xlim())
        ticks = ax_top.get_xticks()
        ax_top2.set_xticks(ticks)
        ax_top2.set_xticklabels([f"{tick / top_axis_factor:.2f}" if np.isfinite(tick) else "" for tick in ticks])
        ax_top2.set_xlabel(r"$\eta=\alpha/\rho$")

    fig.savefig(out_base.with_suffix(".pdf"), dpi=220, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    plot_panel(
        load_rows(args.input_dir / "relic_vs_alpha.csv"),
        x_field="alpha",
        xlabel=r"$\alpha$",
        out_base=args.input_dir / "relic_vs_alpha",
        vlines=[],
        top_axis_factor=0.01,
        show_tree=True,
    )
    plot_panel(
        load_rows(args.input_dir / "relic_vs_re_u.csv"),
        x_field="uhat_re",
        xlabel=r"$\widehat{u}_{\rm re}=M^2\,{\rm Re}\,u$",
        out_base=args.input_dir / "relic_vs_re_u",
        vlines=[(0.0, "zero", "--"), (0.5325528889244718, "benchmark", "-")],
        show_tree=True,
    )
    plot_panel(
        load_rows(args.input_dir / "relic_vs_im_u.csv"),
        x_field="uhat_im",
        xlabel=r"$\widehat{u}_{\rm im}=M^2(-{\rm Im}\,u)$",
        out_base=args.input_dir / "relic_vs_im_u",
        vlines=[(0.01472921211179588, "benchmark", "-")],
        log_x=True,
        show_tree=True,
    )
    print(f"wrote {args.input_dir / 'relic_vs_alpha.pdf'}")
    print(f"wrote {args.input_dir / 'relic_vs_re_u.pdf'}")
    print(f"wrote {args.input_dir / 'relic_vs_im_u.pdf'}")


if __name__ == "__main__":
    main()
