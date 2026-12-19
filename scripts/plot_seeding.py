"""Plot the three outcomes with independent percentage axes."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]


def plot():
    with (ROOT / "reference/seeding/summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for ax, metric, title in zip(axes, ["active_t10", "final", "extinct"],
                                ["Active at step 10", "Active at steps 150–199", "Extinct by step 199"]):
        for strategy, label, color, marker in [
                ("hub", "Highest degree", "#00766B", "o"),
                ("uniform", "Uniform random", "#D05332", "s"),
                ("leaf", "Lowest degree", "#515897", "^")]:
            subset = [r for r in rows if r["strategy"] == strategy]
            ax.plot([r["beta"] for r in subset], [float(r[metric]) for r in subset],
                    marker=marker, color=color, label=label, lw=2, ms=6, alpha=.88)
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(bottom=-.015)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_xlabel("Transmission probability β", labelpad=9)
    fig.subplots_adjust(left=.055, right=.98, bottom=.18, top=.73, wspace=.27)
    fig.suptitle("Where diffusion starts", x=.055, y=.96, ha="left", weight="bold", fontsize=18)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper right",
               frameon=False, bbox_to_anchor=(.99, .97))
    fig.savefig(ROOT / "reference/seeding/outcomes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
