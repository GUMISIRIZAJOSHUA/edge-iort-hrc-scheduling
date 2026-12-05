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

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

for architecture, group in df.groupby("Architecture"):
    group = group.sort_values("K")

    axes[0].plot(
        group["K"],
        group["Makespan_Availability_pct"],
        marker="o",
        linewidth=2,
        color=colors[architecture],
        label=architecture,
    )

    axes[1].plot(
        group["K"],
        group["Repair_Events"],
        marker="o",
        linewidth=2,
        color=colors[architecture],
        label=architecture,
    )

axes[0].set_title("(a) Schedule availability")
axes[0].set_xlabel("Task scale, K")
axes[0].set_ylabel("Valid-makespan availability (%)")
axes[0].set_xticks(sorted(df["K"].unique()))
axes[0].set_ylim(0, 108)
axes[0].grid(alpha=0.25, linestyle="--")

axes[1].set_title("(b) Schedule-repair activity")
axes[1].set_xlabel("Task scale, K")
axes[1].set_ylabel("Mean repair events")
axes[1].set_xticks(sorted(df["K"].unique()))
axes[1].grid(alpha=0.25, linestyle="--")

handles, labels = axes[0].get_legend_handles_labels()

for ax in axes:
    ax.legend().remove()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    frameon=False,
)

fig.tight_layout(rect=(0, 0.10, 1, 1))

png = output / "Figure_6_4_schedule_availability_and_recovery.png"
pdf = output / "Figure_6_4_schedule_availability_and_recovery.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")

print("Created:", png)
print("Created:", pdf)