from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from math import sqrt

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
INPUT = PACKAGE_ROOT / "data" / "trial_level_results.csv"
OUT = PACKAGE_ROOT / "results"

VARIANTS = [
    "centralized_hard_uncertain",
    "edge_full_hard_uncertain",
    "edge_hard_point",
    "edge_weighted_point",
    "edge_weighted_uncertain",
]

LABELS = {
    "centralized_hard_uncertain": "Centralized\nhard + uncertain",
    "edge_full_hard_uncertain": "Edge full\nhard + uncertain",
    "edge_hard_point": "Edge hard\npoint",
    "edge_weighted_point": "Edge weighted\npoint",
    "edge_weighted_uncertain": "Edge weighted\nuncertain",
}

COLORS = {
    "centralized_hard_uncertain": "#6B7280",
    "edge_full_hard_uncertain": "#0072B2",
    "edge_hard_point": "#56B4E9",
    "edge_weighted_point": "#E69F00",
    "edge_weighted_uncertain": "#CC79A7",
}

SCENARIOS = [
    "Baseline",
    "30% packet loss",
    "50% packet loss",
    "15-s blackout",
    "30-s blackout",
]

K_VALUES = [8, 20, 50, 100]
Z = 1.96

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 120,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def ci_prop(p, n):
    se = np.sqrt(p * (1 - p) / n)
    lo = np.maximum(0, p - Z * se)
    hi = np.minimum(1, p + Z * se)
    return lo, hi

def save_both(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

d = pd.read_csv(INPUT)
d["Safe_Schedule"] = (
    (d["Schedule_Produced"] == 1) &
    (d["Strictly_Feasible"] == 1)
).astype(int)

d["Method_Variant"] = pd.Categorical(
    d["Method_Variant"], categories=VARIANTS, ordered=True
)
d["Scenario"] = pd.Categorical(
    d["Scenario"], categories=SCENARIOS, ordered=True
)
d["K"] = pd.Categorical(d["K"], categories=K_VALUES, ordered=True)

overall = (
    d.groupby("Method_Variant", observed=True)
    .agg(
        Trials=("Safe_Schedule", "size"),
        Safe_Schedule_Availability=("Safe_Schedule", "mean"),
        Schedule_Produced=("Schedule_Produced", "mean"),
        Strictly_Feasible=("Strictly_Feasible", "mean"),
        Fallback_Activated=("Fallback_Activated", "mean"),
        Hard_Constraint_Violations=("Hard_Constraint_Violations", "mean"),
        Total_Decision_Latency_ms=("Total_Decision_Latency_ms", "mean"),
    )
    .reset_index()
)

scenario = (
    d.groupby(["Scenario", "Method_Variant"], observed=True)
    .agg(
        Trials=("Safe_Schedule", "size"),
        Safe_Schedule_Availability=("Safe_Schedule", "mean"),
    )
    .reset_index()
)
scenario[["CI_Low", "CI_High"]] = np.array(
    [ci_prop(p, n) for p, n in zip(
        scenario["Safe_Schedule_Availability"], scenario["Trials"]
    )]
)

scale = (
    d.groupby(["Scenario", "K", "Method_Variant"], observed=True)
    .agg(
        Trials=("Safe_Schedule", "size"),
        Safe_Schedule_Availability=("Safe_Schedule", "mean"),
    )
    .reset_index()
)
scale[["CI_Low", "CI_High"]] = np.array(
    [ci_prop(p, n) for p, n in zip(
        scale["Safe_Schedule_Availability"], scale["Trials"]
    )]
)

def paired_effect(comparator, comparison_label):
    keys = ["K", "Scenario", "Replicate"]
    metrics = ["Safe_Schedule", "Hard_Constraint_Violations", "Total_Decision_Latency_ms"]
    full = d[d["Method_Variant"] == "edge_full_hard_uncertain"].set_index(keys)
    base = d[d["Method_Variant"] == comparator].set_index(keys)

    rows = []
    names = {
        "Safe_Schedule": "Safe schedule availability (proportion)",
        "Hard_Constraint_Violations": "Hard-constraint violations / trial",
        "Total_Decision_Latency_ms": "Total decision latency (ms)",
    }

    for metric in metrics:
        delta = (full[metric] - base[metric]).dropna()
        n = len(delta)
        mean = delta.mean()
        se = delta.std(ddof=1) / sqrt(n)
        rows.append({
            "Comparison": comparison_label,
            "Outcome": names[metric],
            "Metric": metric,
            "Mean_Difference": mean,
            "CI_Low": mean - Z * se,
            "CI_High": mean + Z * se,
            "N_Paired": n,
        })
    return pd.DataFrame(rows)

effects = pd.concat([
    paired_effect(
        "centralized_hard_uncertain",
        "Full edge minus centralized"
    ),
    paired_effect(
        "edge_hard_point",
        "Full edge minus hard-point"
    ),
], ignore_index=True)

overall_display = overall.copy()
for c in [
    "Safe_Schedule_Availability",
    "Schedule_Produced",
    "Strictly_Feasible",
    "Fallback_Activated",
]:
    overall_display[c] = 100 * overall_display[c]

scenario_display = scenario.copy()
for c in ["Safe_Schedule_Availability", "CI_Low", "CI_High"]:
    scenario_display[c] = 100 * scenario_display[c]

scale_display = scale.copy()
for c in ["Safe_Schedule_Availability", "CI_Low", "CI_High"]:
    scale_display[c] = 100 * scale_display[c]

effects_display = effects.copy()
mask_safe = effects_display["Metric"].eq("Safe_Schedule")
effects_display.loc[mask_safe, ["Mean_Difference", "CI_Low", "CI_High"]] *= 100

overall_display.to_csv(OUT / "table_1_overall_method_outcomes.csv", index=False)
scenario_display.to_csv(OUT / "table_2_safe_schedule_by_scenario.csv", index=False)
scale_display.to_csv(OUT / "table_s1_safe_schedule_by_scale_scenario.csv", index=False)
effects_display.to_csv(OUT / "table_3_paired_effect_estimates.csv", index=False)

with pd.ExcelWriter(OUT / "results_section_tables.xlsx", engine="openpyxl") as writer:
    overall_display.to_excel(writer, sheet_name="Table_1_Overall", index=False)
    scenario_display.to_excel(writer, sheet_name="Table_2_Scenario", index=False)
    effects_display.to_excel(writer, sheet_name="Table_3_Effects", index=False)
    scale_display.to_excel(writer, sheet_name="Table_S1_Scale", index=False)

fig, ax = plt.subplots(figsize=(10.8, 5.7), constrained_layout=True)
x = np.arange(len(SCENARIOS))
offsets = np.linspace(-0.28, 0.28, len(VARIANTS))

for offset, variant in zip(offsets, VARIANTS):
    q = scenario[scenario["Method_Variant"] == variant].set_index("Scenario").reindex(SCENARIOS)
    y = 100 * q["Safe_Schedule_Availability"].to_numpy()
    lo = y - 100 * q["CI_Low"].to_numpy()
    hi = 100 * q["CI_High"].to_numpy() - y
    ax.errorbar(
        x + offset, y, yerr=[lo, hi],
        fmt="o-", lw=1.8, ms=5, capsize=3,
        color=COLORS[variant], label=LABELS[variant].replace("\n", " "),
    )

ax.set_xticks(x)
ax.set_xticklabels(SCENARIOS)
ax.set_ylabel("Safe-schedule availability (%)")
ax.set_xlabel("Network condition")
ax.set_ylim(-3, 105)
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.grid(axis="y", alpha=0.25)
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.19))
ax.set_title("Safe-schedule availability by network condition")
save_both(fig, "figure_1_safe_schedule_by_scenario")

fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.2), sharey=True, constrained_layout=True)

for ax, scenario_name in zip(axes, SCENARIOS):
    qscenario = scale[scale["Scenario"] == scenario_name]
    for variant in VARIANTS:
        q = qscenario[qscenario["Method_Variant"] == variant].set_index("K").reindex(K_VALUES)
        y = 100 * q["Safe_Schedule_Availability"].to_numpy()
        lo = y - 100 * q["CI_Low"].to_numpy()
        hi = 100 * q["CI_High"].to_numpy() - y
        ax.errorbar(
            K_VALUES, y, yerr=[lo, hi],
            marker="o", lw=1.7, ms=4.5, capsize=2.5,
            color=COLORS[variant]
        )
    ax.set_title(scenario_name)
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("Task scale K")
    ax.set_ylim(-3, 105)
    ax.grid(axis="y", alpha=0.25)

axes[0].set_ylabel("Safe-schedule availability (%)")
axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=100))
handles = [
    plt.Line2D([0], [0], color=COLORS[v], marker="o", lw=1.7,
               label=LABELS[v].replace("\n", " "))
    for v in VARIANTS
]
fig.legend(handles=handles, ncol=5, frameon=False, loc="upper center",
           bbox_to_anchor=(0.5, 1.12))
fig.suptitle("Safe-schedule availability by task scale and network condition", y=1.20)
save_both(fig, "figure_2_safe_schedule_by_scale")

effect_panels = [
    ("Safe_Schedule", "Safe-schedule difference\n(percentage points)"),
    ("Hard_Constraint_Violations", "Hard-constraint violation difference\n(per trial)"),
    ("Total_Decision_Latency_ms", "Total decision-latency difference (ms)"),
]

fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.1), constrained_layout=True)

for ax, (metric, xlabel) in zip(axes, effect_panels):
    q = effects_display[effects_display["Metric"] == metric].copy()
    q = q.set_index("Comparison").reindex([
        "Full edge minus centralized",
        "Full edge minus hard-point",
    ]).reset_index()

    y = np.arange(len(q))[::-1]
    mean = q["Mean_Difference"].to_numpy()
    low = q["CI_Low"].to_numpy()
    high = q["CI_High"].to_numpy()

    ax.axvline(0, color="black", lw=1, ls="--", alpha=0.75)
    ax.errorbar(
        mean, y, xerr=[mean - low, high - mean],
        fmt="o", ms=7, capsize=4, color="#0072B2", lw=1.8
    )
    ax.set_yticks(y)
    ax.set_yticklabels(["Full edge − centralized", "Full edge − hard-point"])
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.25)

    if metric == "Safe_Schedule":
        ax.xaxis.set_major_formatter(lambda val, pos: f"{val:.0f}")

    for yi, m, lo, hi, n in zip(y, mean, low, high, q["N_Paired"]):
        text = f"{m:.1f} [{lo:.1f}, {hi:.1f}]" if metric == "Safe_Schedule" else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
        ax.annotate(text, (m, yi), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8)

fig.suptitle("Paired effect estimates: full edge minus comparison method", y=1.03)
save_both(fig, "figure_3_paired_effects")

trade = (
    d.groupby("Method_Variant", observed=True)
    .agg(
        Schedule_Produced=("Schedule_Produced", "mean"),
        Strictly_Feasible=("Strictly_Feasible", "mean"),
        Safe_Schedule=("Safe_Schedule", "mean"),
    )
    .reset_index()
)

fig, ax = plt.subplots(figsize=(7.5, 6.2), constrained_layout=True)
ax.plot([0, 100], [0, 100], ls="--", color="black", lw=1, alpha=0.6)

for _, row in trade.iterrows():
    v = row["Method_Variant"]
    xval = 100 * row["Schedule_Produced"]
    yval = 100 * row["Strictly_Feasible"]
    ax.scatter(xval, yval, s=105, color=COLORS[v], edgecolor="black",
               linewidth=0.6, zorder=3)
    ax.annotate(
        LABELS[v].replace("\n", " "),
        (xval, yval), xytext=(6, 6), textcoords="offset points",
        fontsize=8.5
    )

ax.set_xlim(0, 105)
ax.set_ylim(0, 105)
ax.set_xlabel("Schedule production rate (%)")
ax.set_ylabel("Strict feasibility rate (%)")
ax.xaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.grid(alpha=0.25)
ax.set_title("Decision availability versus strict feasibility")
save_both(fig, "supplementary_figure_s1_availability_feasibility_tradeoff")

captions = """FIGURE 1. Safe-schedule availability by network condition. Safe schedule is defined as a produced schedule that is strictly feasible. Points show the mean across 200 trials per method-scenario condition (four task scales × 50 replications); error bars are approximate 95% normal confidence intervals for binomial proportions.

FIGURE 2. Safe-schedule availability by task scale and network condition. Each point summarizes 50 replications for a method, task-scale, and network-condition cell. Error bars are approximate 95% normal confidence intervals for binomial proportions.

FIGURE 3. Paired effect estimates for the full edge method relative to centralized and hard-point edge comparators. Points are paired mean differences and horizontal intervals are approximate 95% normal confidence intervals. Safe-schedule effects are expressed in percentage points. All safe-schedule and violation comparisons use n=1,000 matched pairs. The full-edge versus centralized latency comparison uses n=433 matched non-missing pairs; all other latency comparisons use n=1,000 pairs.

SUPPLEMENTARY FIGURE S1. Decision availability versus strict feasibility. The dashed identity line represents equal schedule-production and strict-feasibility rates. Points below the line indicate that some produced schedules are not strictly feasible.
"""
(OUT / "figure_captions.txt").write_text(captions, encoding="utf-8")

readme = f"""Results-section artifacts generated from:
{INPUT}

Outputs:
- figure_1_safe_schedule_by_scenario.png / .pdf
- figure_2_safe_schedule_by_scale.png / .pdf
- figure_3_paired_effects.png / .pdf
- supplementary_figure_s1_availability_feasibility_tradeoff.png / .pdf
- table_1_overall_method_outcomes.csv
- table_2_safe_schedule_by_scenario.csv
- table_3_paired_effect_estimates.csv
- table_s1_safe_schedule_by_scale_scenario.csv
- results_section_tables.xlsx
- figure_captions.txt
"""
(OUT / "README.txt").write_text(readme, encoding="utf-8")

print("Results-section artifacts generated in:")
print(OUT.resolve())
print("\nGenerated files:")
for path in sorted(OUT.iterdir()):
    print(" -", path.name)