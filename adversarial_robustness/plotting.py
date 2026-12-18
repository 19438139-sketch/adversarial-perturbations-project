"""Plots from actual metrics CSV files; no example results are fabricated."""

from pathlib import Path


def plot_metrics(metrics_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    path = Path(metrics_path)
    frame = pd.read_csv(path)
    out = path.parent / "figures"
    out.mkdir(exist_ok=True)
    multiple_settings = frame.groupby(["attack", "epsilon"]).size().max() > 1
    for column, ylabel in [("accuracy_under_attack", "Accuracy under attack (%)"),
                           ("attack_success_rate", "Attack success rate (%)"),
                           ("attack_seconds_per_image", "Attack generation time (seconds/image)")]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for method, group in frame.groupby("attack", sort=False):
            if multiple_settings:
                for divisor, subset in group.groupby("step_divisor"):
                    subset = subset.sort_values("iterations")
                    scale = 100 if column != "attack_seconds_per_image" else 1
                    ax.plot(subset["iterations"], subset[column] * scale, marker="o", label=f"{method}, step=epsilon/{divisor:g}")
                ax.set_xlabel("PGD iterations")
            else:
                group = group.sort_values("epsilon")
                scale = 100 if column != "attack_seconds_per_image" else 1
                ax.plot(group["epsilon"] * 255, group[column] * scale, marker="o", label=method)
                ax.set_xlabel("L-infinity budget (pixel levels out of 255)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{column}.png", dpi=200)
        fig.savefig(out / f"{column}.pdf")
        plt.close(fig)
    print(f"Figures: {out}")
    return out
