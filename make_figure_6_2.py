from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
results = root / "data_derived"
output = root / "figures"
output.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    results / "Table_6_3_impairment_manuscript_values.csv",
    encoding="utf-8-sig"
)

df = df[
    df["Scenario"].astype(str).str.contains(
        "15-s blackout|30-s blackout",
        regex=True,
    )
].copy()

df["State_Estimation_Continuity_pct_Mean"] = pd.to_numeric(
    df["State_Estimation_Continuity_pct_Mean"],
    errors="coerce",
)

summary = (
    df.groupby(
        ["Scenario", "Architecture"],
        as_index=False,
    )["State_Estimation_Continuity_pct_Mean"]
    .mean()
)

scenario_order = ["15-s blackout", "30-s blackout"]

colors = {
    "Centralized DT-NCS": "#D55E00",
    "Proposed edge-native IoRT": "#0072B2",
}

architectures = [
    "Centralized DT-NCS",
    "Proposed edge-native IoRT",
]

x = np.arange(len(scenario_order))
width = 0.34

fig, ax = plt.subplots(figsize=(7.6, 4.8))

for index, architecture in enumerate(architectures):
    values = []

    for scenario in scenario_order:
        row = summary[
            (summary["Scenario"] == scenario)
            & (summary["Architecture"] == architecture)
        ]

        if row.empty:
            values.append(float("nan"))
        else:
            values.append(
                row[
                    "State_Estimation_Continuity_pct_Mean"
                ].iloc[0]
            )

    offsets = x + (index - 0.5) * width

    bars = ax.bar(
        offsets,
        values,
        width=width,
        color=colors[architecture],
        label=architecture,
    )

    ax.bar_label(
        bars,
        labels=[
            "" if pd.isna(value) else f"{value:.1f}%"
            for value in values
        ],
        padding=3,
        fontsize=9,
    )

ax.set_xticks(x)
ax.set_xticklabels(["15-s blackout", "30-s blackout"])
ax.set_xlabel("Communication-blackout scenario")
ax.set_ylabel("State-estimation continuity (%)")
ax.set_title("State-estimation continuity during blackouts")
ax.set_ylim(0, 108)
ax.grid(axis="y", alpha=0.25, linestyle="--")
ax.legend(frameon=False, loc="upper right")

fig.tight_layout()

png = output / "Figure_6_2_state_estimation_blackout_continuity.png"
pdf = output / "Figure_6_2_state_estimation_blackout_continuity.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")

print("Created:", png)
print("Created:", pdf)