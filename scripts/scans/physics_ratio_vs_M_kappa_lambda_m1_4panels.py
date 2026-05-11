#!/usr/bin/env python3
"""Scan ratio R(M/m_phi, kappa/M, v) = S_full / S_standard for lambda_m = 1.0."""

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

if __name__ == "__main__":
    mphi = 0.001  # 1 MeV
    lambda_m = 1.0
    lambda_h = 0.1
    lambda_3 = 0.0
    velocities = [0.2, 0.01, 0.001, 0.0001]
    
    # kappa/M values from 0 to 4π
    kappa_over_M_values = np.linspace(0, 4 * np.pi, 9)
    
    # M/m_phi range: log scale from 10 to 10^7
    M_over_mphi_log = np.logspace(1, 7, 100)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(kappa_over_M_values)))
    
    for idx, v in enumerate(velocities):
        ax = axes[idx]
        
        for k_idx, kappa_over_M in enumerate(kappa_over_M_values):
            ratios = []
            valid_M = []
            
            for M_over_mphi in M_over_mphi_log:
                M = M_over_mphi * mphi
                kappa = kappa_over_M * M
                mu = M
                
                try:
                    params = ModelParams(
                        M=M,
                        mphi=mphi,
                        kappa=kappa,
                        lambda_h=lambda_h,
                        lambda_m=lambda_m,
                        lambda_3=lambda_3,
                        mu=mu,
                    )
                    enhancement = full_enhancement(params, v)
                    
                    if enhancement.S_standard > 0 and enhancement.S_full > 0:
                        ratio = enhancement.S_full / enhancement.S_standard
                        ratios.append(ratio)
                        valid_M.append(M_over_mphi)
                except Exception as e:
                    pass
            
            if len(ratios) > 0:
                label = f"κ/M = {kappa_over_M:.2f}"
                ax.semilogx(valid_M, ratios, "o-", color=colors[k_idx], label=label, markersize=3, linewidth=1.5)
        
        ax.set_xlabel(r"$M / m_\phi$")
        ax.set_ylabel(r"$S_{\rm full} / S_{\rm standard}$")
        ax.set_title(f"$v = {v}$, $\\lambda_m = 1$")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize="small", loc="best")
        ax.set_xlim(10, 1e7)
    
    fig.suptitle(r"Enhancement ratio vs $M/m_\phi$ for multiple $\kappa/M$ values, $\lambda_m = 1$", fontsize=12, y=0.995)
    fig.tight_layout()
    
    fig_dir = REPO_ROOT / "figures" / "physics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    out_png = fig_dir / "ratio_vs_M_kappa_lambda_m1_4panels_mphi1MeV.png"
    out_pdf = fig_dir / "ratio_vs_M_kappa_lambda_m1_4panels_mphi1MeV.pdf"
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    print(f"Saved plot to {out_png} and {out_pdf}")
