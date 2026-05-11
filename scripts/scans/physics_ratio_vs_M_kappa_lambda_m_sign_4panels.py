#!/usr/bin/env python3
"""Plot S_full / S_standard vs M/m_phi for lambda_m = ±1 and selected kappa/M values."""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if _HERE.parent.name in {"checks", "scans", "figures"} else _HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt

from simp.parameters import ModelParams
from simp.sommerfeld import full_enhancement


def compute_ratio_series(
    M_over_mphi_values: np.ndarray,
    mphi: float,
    lambda_h: float,
    lambda_m: float,
    lambda_3: float,
    kappa_over_M: float,
    v: float,
) -> tuple[np.ndarray, np.ndarray]:
    Ms: list[float] = []
    ratios: list[float] = []
    for M_over_mphi in M_over_mphi_values:
        M = M_over_mphi * mphi
        kappa = kappa_over_M * M
        try:
            params = ModelParams(
                M=M,
                mphi=mphi,
                kappa=kappa,
                lambda_h=lambda_h,
                lambda_m=lambda_m,
                lambda_3=lambda_3,
                mu=M,
            )
            enh = full_enhancement(params, v)
            if enh.S_standard > 0 and enh.S_full > 0 and np.isfinite(enh.S_standard) and np.isfinite(enh.S_full):
                Ms.append(M_over_mphi)
                ratios.append(float(enh.S_full / enh.S_standard))
        except Exception:
            continue
    return np.array(Ms), np.array(ratios)


if __name__ == "__main__":
    mphi = 1.0  # 1 GeV
    lambda_h = 0.1
    lambda_3 = 0.0
    velocities = [0.2, 0.01, 0.001, 0.0001]
    kappa_over_M_values = [0.1, 1.0, 2.0, 3.0]
    lambda_m_values = [1.0, -1.0, 0.0]
    line_styles = {1.0: "-", -1.0: "--", 0.0: ":"}

    M_over_mphi_log = np.logspace(1, 7, 150)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes = axes.flatten()
    colors = plt.cm.tab10(np.linspace(0, 1, len(kappa_over_M_values)))

    for idx, v in enumerate(velocities):
        ax = axes[idx]
        for k_idx, kappa_over_M in enumerate(kappa_over_M_values):
            for lambda_m in lambda_m_values:
                M_values, ratios = compute_ratio_series(
                    M_over_mphi_values=M_over_mphi_log,
                    mphi=mphi,
                    lambda_h=lambda_h,
                    lambda_m=lambda_m,
                    lambda_3=lambda_3,
                    kappa_over_M=kappa_over_M,
                    v=v,
                )
                if M_values.size == 0:
                    continue
                label = f"κ/M = {kappa_over_M:.1f}, λ_m = {lambda_m:+.0f}"
                ax.semilogx(
                    M_values,
                    ratios,
                    color=colors[k_idx],
                    linestyle=line_styles[lambda_m],
                    linewidth=1.7,
                    label=label,
                )

        ax.set_xlabel(r"$M / m_\phi$", fontsize=14)
        ax.set_ylabel(r"$S_{\rm full} / S_{\rm standard}$", fontsize=14)
        ax.set_title(rf"$v = {v}$")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.set_xlim(10, 1e7)
        ax.legend(fontsize="small", loc="best", ncol=2)

    fig.suptitle(r"Ratio $S_{\mathrm{full}}/S_{\mathrm{standard}}$ vs $M / m_{\phi}$ for $\kappa/M = 0.1, 0.5, 1, 2$ and $\lambda_m = \pm 1$", fontsize=14, y=1.02)

    fig_dir = REPO_ROOT / "figures" / "physics"
    fig_dir.mkdir(parents=True, exist_ok=True)

    out_png = fig_dir / "ratio_vs_M_kappa_lambda_m_sign_4panels_mphi1GeV.png"
    out_pdf = fig_dir / "ratio_vs_M_kappa_lambda_m_sign_4panels_mphi1GeV.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    print(f"Saved plot to {out_png} and {out_pdf}")
