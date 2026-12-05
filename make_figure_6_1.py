from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
results = root / "data_derived"
output = root / "figures"
output.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    results / "Table_6_1_latency.csv",
    encoding="utf-8-sig"
)

df["Total_Decision_Latency_ms_Mean"] = pd.to_numeric(
    df["Total_Decision_Latency_ms_Mean"],
    errors="coerce",
)

df["Total_Decision_Latency_ms_Availability_pct"] = pd.to_numeric(
    df["Total_Decision_Latency_ms_Availability_pct"],
    errors="coerce",
)

summary = (
    df.groupby(
        ["K", "Architecture"],
        as_index=False,
    ).agg(
        Total_Decision_Latency_ms_Mean=(
            "Total_Decision_Latency_ms_Mean",
            "mean",
        ),
        Total_Decision_Latency_ms_Availability_pct=(
            "Total_Decision_Latency_ms_Availability_pct",
            "mean",
        ),
    )
)

colors = {
    "Centralized DT-NCS": "#D55E00",
    "Proposed edge-native IoRT": "#0072B2",
}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

for architecture, group in summary.groupby("Architecture"):
    group = group.sort_values("K")

    axes[0].plot(
        group["K"],
        group["Total_Decision_Latency_ms_Mean"],
        marker="o",
        linewidth=2,
        color=colors[architecture],
        label=architecture,
    )

    axes[1].plot(
        group["K"],
        group["Total_Decision_Latency_ms_Availability_pct"],
        marker="o",
        linewidth=2,
        color=colors[architecture],
        label=architecture,
    )

axes[0].set_title("(a) Valid decision latency")
axes[0].set_xlabel("Task scale, K")
axes[0].set_ylabel("Total decision latency (ms)")
axes[0].set_xticks(sorted(summary["K"].unique()))
axes[0].grid(alpha=0.25, linestyle="--")

axes[1].set_title("(b) Latency availability")
axes[1].set_xlabel("Task scale, K")
axes[1].set_ylabel("Availability (%)")
axes[1].set_xticks(sorted(summary["K"].unique()))
axes[1].set_ylim(0, 108)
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

png = output / "Figure_6_1_total_decision_latency_scaling.png"
pdf = output / "Figure_6_1_total_decision_latency_scaling.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")

print("Created:", png)
print("Created:", pdf)