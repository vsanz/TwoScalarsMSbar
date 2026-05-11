import os
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == "__main__":
    csv_path = os.path.join("data", "physics", "resonance_solver_comparison.csv")
    fig_dir = os.path.join("figures", "physics")
    os.makedirs(fig_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    df = df[df["method"] != "Radau"]

    df["tol_label"] = df["rtol"].astype(str) + ", " + df["atol"].astype(str)
    df["xmax_label"] = "x_max=" + df["x_max"].astype(str)
    df["group_label"] = df["method"] + ", " + df["tol_label"] + ", " + df["xmax_label"]

    methods = ["DOP853", "RK45", "BDF"]
    colors = {"DOP853": "tab:blue", "RK45": "tab:orange", "BDF": "tab:green"}
    linestyles = {10.0: "-", 20.0: "--", 40.0: ":"}

    fig, ax = plt.subplots(figsize=(10, 6))
    for method in methods:
        method_df = df[df["method"] == method]
        for x_max in sorted(method_df["x_max"].unique()):
            subset = method_df[method_df["x_max"] == x_max]
            for tol_label, group in subset.groupby("tol_label"):
                label = f"{method}, {tol_label}, x_max={x_max}"
                ax.plot(
                    group["M_over_mphi"],
                    group["ratio"],
                    label=label,
                    color=colors[method],
                    linestyle=linestyles[x_max],
                    alpha=0.85,
                )

    ax.set_xlabel(r"$M / m_\phi$")
    ax.set_ylabel(r"$S_{\rm full} / S_{\rm standard}$")
    ax.set_title("Resonance solver comparison: ratio vs $M/m_\phi$\n" +
                 r"$v = 10^{-4}, \lambda_m = 4\pi, \kappa/M = 0.5$")
    ax.set_xlim(df["M_over_mphi"].min(), df["M_over_mphi"].max())
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize="small", loc="best", ncol=1)
    fig.tight_layout()

    out_png = os.path.join(fig_dir, "resonance_solver_comparison_ratio_vs_M.png")
    out_pdf = os.path.join(fig_dir, "resonance_solver_comparison_ratio_vs_M.pdf")
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_pdf)
    print(f"Saved plot to {out_png} and {out_pdf}")
