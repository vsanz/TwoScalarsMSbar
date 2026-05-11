#!/usr/bin/env python3
"""Scan ratio R(M/m_phi, kappa/M, v) = S_full / S_standard for lambda_m = -1.0."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement


def compute_ratio_segments(M_values: np.ndarray, params_base: dict[str, float], v: float) -> list[tuple[np.ndarray, np.ndarray]]:
    segments: list[tuple[np.ndarray, np.ndarray]] = []
    current_M: list[float] = []
    current_ratio: list[float] = []

    for M_over_mphi in M_values:
        M = M_over_mphi * params_base["mphi"]
        kappa = params_base["kappa_over_M"] * M
        try:
            params = ModelParams(
                M=M,
                mphi=params_base["mphi"],
                kappa=kappa,
                lambda_h=params_base["lambda_h"],
                lambda_m=params_base["lambda_m"],
                lambda_3=params_base["lambda_3"],
                mu=M,
            )
            enhancement = full_enhancement(params, v)
            if enhancement.S_standard > 0 and enhancement.S_full > 0 and np.isfinite(enhancement.S_standard) and np.isfinite(enhancement.S_full):
                ratio = enhancement.S_full / enhancement.S_standard
                current_M.append(M_over_mphi)
                current_ratio.append(ratio)
            else:
                if current_M:
                    segments.append((np.array(current_M), np.array(current_ratio)))
                    current_M = []
                    current_ratio = []
        except Exception:
            if current_M:
                segments.append((np.array(current_M), np.array(current_ratio)))
                current_M = []
                current_ratio = []

    if current_M:
        segments.append((np.array(current_M), np.array(current_ratio)))

    return segments


if __name__ == "__main__":
    mphi = 0.001  # 1 MeV
    lambda_m = -1.0
    lambda_h = 0.1
    lambda_3 = 0.0
    velocities = [0.2, 0.01, 0.001, 0.0001]
    
    # kappa/M values from 0 to 4π
    kappa_over_M_values = np.linspace(0.0, 4.0 * np.pi, 8)
    
    # M/m_phi range: log scale from 10 to 10^7
    M_over_mphi_log = np.logspace(1, 7, 100)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(kappa_over_M_values)))

    for idx, v in enumerate(velocities):
        ax = axes[idx]
        print(f"Computing v={v}...")
        for k_idx, kappa_over_M in enumerate(kappa_over_M_values):
            segments = compute_ratio_segments(M_over_mphi_log, {
                "mphi": mphi,
                "lambda_h": lambda_h,
                "lambda_m": lambda_m,
                "lambda_3": lambda_3,
                "kappa_over_M": kappa_over_M,
            }, v)

            for seg_M, seg_ratio in segments:
                if seg_M.size > 1:
                    ax.semilogx(seg_M, seg_ratio, color=colors[k_idx], linewidth=1.5)
                elif seg_M.size == 1:
                    ax.plot(seg_M, seg_ratio, "o", color=colors[k_idx], markersize=4)

        for k_idx, kappa_over_M in enumerate(kappa_over_M_values):
            ax.plot([], [], color=colors[k_idx], linewidth=1.5, label=f"κ/M = {kappa_over_M:.2f}")

        ax.set_xlabel(r"$M / m_\phi$")
        ax.set_ylabel(r"$S_{\rm full} / S_{\rm standard}$")
        ax.set_title(f"$v = {v}$, $\\lambda_m = -1$")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_xlim(10, 1e7)
        ax.legend(fontsize="small", loc="best", ncol=2)

    fig.suptitle(r"Enhancement ratio vs $M/m_\phi$ for multiple $\kappa/M$ values, $\lambda_m = -1$", fontsize=12, y=0.995)
    fig.tight_layout()
    
    fig_dir = REPO_ROOT / "figures" / "physics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    out_png = fig_dir / "ratio_vs_M_kappa_lambda_m_minus1_4panels_mphi1MeV.png"
    out_pdf = fig_dir / "ratio_vs_M_kappa_lambda_m_minus1_4panels_mphi1MeV.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    print(f"Saved plot to {out_png} and {out_pdf}")
