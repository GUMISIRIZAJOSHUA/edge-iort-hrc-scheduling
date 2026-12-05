from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "data_derived"
output = root / "figures"
output.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    results / "Table_6_4_resources_final.csv",
    encoding="utf-8-sig"
)

colors = {
    "Centralized DT-NCS": "#D55E00",
    "Proposed edge-native IoRT": "#0072B2",
}

panels = [
    ("Local_CPU_ms", "Local-state CPU time (ms)", "(a) Local-state CPU"),
    ("Scheduler_Memory_MB", "Scheduler memory (MB)", "(b) Scheduler memory"),
    ("Throughput_events_s", "Feature throughput (events/s)", "(c) Feature throughput"),
    ("GA_Generations", "GA generations", "(d) Optimization iterations"),
]

fig, axes = plt.subplots(2, 2, figsize=(10, 7))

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

handles, labels = axes[0, 0].get_legend_handles_labels()

for ax in axes.ravel():
    ax.legend().remove()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    frameon=False,
)

fig.tight_layout(rect=(0, 0.07, 1, 1))

png = output / "Figure_6_3_computational_resource_scaling.png"
pdf = output / "Figure_6_3_computational_resource_scaling.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")

print("Created:", png)
print("Created:", pdf)