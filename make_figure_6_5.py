from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "data_derived"
output = root / "figures"
output.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    results / "Table_6_5_optimization_final.csv",
    encoding="utf-8-sig"
)

colors = {
    "Centralized DT-NCS": "#D55E00",
    "Proposed edge-native IoRT": "#0072B2",
}

panels = [
    ("Production_Utility", "Production utility", "(a) Production utility"),
    ("Feasibility_Rate", "Feasibility rate", "(b) Feasibility"),
    ("Peak_Fatigue", "Peak simulated fatigue", "(c) Peak fatigue"),
    ("Ergonomic_Risk", "Mean ergonomic risk", "(d) Ergonomic risk"),
    ("Hard_Violations", "Mean hard violations", "(e) Hard violations"),
]

fig, axes = plt.subplots(2, 3, figsize=(11.5, 7))

for ax, (column, ylabel, title) in zip(axes.ravel(), panels):
    for architecture, group in df.groupby("Architecture"):
        group = group.sort_values("K")

        ax.plot(
            group["K"],
            group[column],
            marker="o",
            linewidth=2,
            color=colors[architecture],
            label=architecture,
        )

    ax.set_title(title)
    ax.set_xlabel("Task scale, K")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(df["K"].unique()))
    ax.grid(alpha=0.25, linestyle="--")

axes[1, 2].axis("off")

handles, labels = axes[0, 0].get_legend_handles_labels()

for ax in axes.ravel()[:5]:
    ax.legend().remove()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    frameon=False,
)

fig.tight_layout(rect=(0, 0.08, 1, 1))

png = output / "Figure_6_5_optimization_quality_and_feasibility.png"
pdf = output / "Figure_6_5_optimization_quality_and_feasibility.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")

print("Created:", png)
print("Created:", pdf)