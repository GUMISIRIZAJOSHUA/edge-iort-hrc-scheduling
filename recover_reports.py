from pathlib import Path
import json
import shutil
import pandas as pd
import numpy as np

RUN_DIR = Path(
    "output/results/edge_native_simulation_final_20260925_110746"
)

TRIAL_PATH = RUN_DIR / "trial_level_results.csv"
EVENT_PATH = RUN_DIR / "event_level_results.csv"

trials = pd.read_csv(TRIAL_PATH)
events = pd.read_csv(EVENT_PATH)

group_cols = ["K", "Scenario", "Architecture"]
trial_group = trials.groupby(group_cols, dropna=False)
event_group = events.groupby(group_cols, dropna=False)


def mean_sd_p95(frame, column, prefix=None):
    label = prefix or column
    valid_n = frame[column].count()
    total_n = frame.size()

    return pd.DataFrame(
        {
            f"{label}_N": valid_n,
            f"{label}_Missing_N": total_n - valid_n,
            f"{label}_Availability_pct": 100.0 * valid_n / total_n,
            f"{label}_Mean": frame[column].mean(),
            f"{label}_SD": frame[column].std(ddof=1),
            f"{label}_P95": frame[column].quantile(0.95),
        }
    )
def mean_rate(frame, column, prefix=None):
    label = prefix or column
    return pd.DataFrame({f"{label}_Mean": frame[column].mean()})


# Table 6.1: Decision-latency summary.
table_6_1 = pd.concat(
    [
        mean_sd_p95(trial_group, "Total_Decision_Latency_ms"),
        mean_sd_p95(trial_group, "Protective_Decision_Latency_ms"),
        mean_sd_p95(trial_group, "Feature_State_Sync_ms"),
        mean_sd_p95(trial_group, "Constraint_Utility_Eval_ms"),
        mean_sd_p95(trial_group, "GA_Optimization_ms"),
        mean_sd_p95(trial_group, "Constraint_Report_ms"),
    ],
    axis=1,
).reset_index()


# Table 6.2: Network impairment, continuity, and event detection.
trial_impairment = pd.concat(
    [
        mean_sd_p95(trial_group, "Packet_Loss_Config_pct"),
        mean_sd_p95(trial_group, "Jitter_Config_ms"),
        mean_sd_p95(trial_group, "Blackout_Duration_s"),
        mean_sd_p95(trial_group, "Packet_Delivery_Ratio_pct"),
        mean_sd_p95(trial_group, "State_Estimation_Continuity_pct"),
        mean_sd_p95(trial_group, "Recovery_Time_s"),
        mean_rate(trial_group, "Fallback_Activated", "Fallback_Activation_Rate"),
    ],
    axis=1,
)

event_impairment = pd.concat(
    [
        mean_rate(event_group, "Expected_Event", "Expected_Events_Per_Trial"),
        mean_rate(event_group, "Detected_Event", "Detected_Events_Per_Trial"),
        mean_rate(event_group, "Missed_Event", "Missed_Events_Per_Trial"),
        mean_sd_p95(
            event_group,
            "Event_Generation_Latency_ms",
            "Event_Generation_Latency_ms",
        ),
        mean_sd_p95(event_group, "State_Age_ms"),
        mean_sd_p95(event_group, "Feature_Quality"),
    ],
    axis=1,
)

table_6_2 = (
    trial_impairment.join(event_impairment, how="outer")
    .reset_index()
)


# Table 6.3: Computational-resource and throughput summary.
table_6_3 = pd.concat(
    [
        mean_sd_p95(trial_group, "Local_State_CPU_ms"),
        mean_sd_p95(trial_group, "Local_State_Memory_MB"),
        mean_sd_p95(trial_group, "Scheduler_Memory_MB"),
        mean_sd_p95(trial_group, "Feature_Throughput_events_s"),
        mean_sd_p95(trial_group, "GA_Generations"),
    ],
    axis=1,
).reset_index()


# Table 6.4: Schedule quality, feasibility, and worker-safety outcomes.
table_6_4 = pd.concat(
    [
        mean_sd_p95(trial_group, "Production_Utility"),
        mean_sd_p95(trial_group, "Makespan_s"),
        mean_sd_p95(trial_group, "Peak_Simulated_Fatigue"),
        mean_sd_p95(trial_group, "Mean_Ergonomic_Risk"),
        mean_sd_p95(trial_group, "Hard_Constraint_Violations"),
        mean_sd_p95(trial_group, "Repair_Events"),
        mean_rate(trial_group, "Feasible", "Feasibility_Rate"),
    ],
    axis=1,
).reset_index()


# Write the repaired table exports into the original completed-run folder.
outputs = {
    "Table_6_1_latency.csv": table_6_1,
    "Table_6_2_impairment.csv": table_6_2,
    "Table_6_3_resources.csv": table_6_3,
    "Table_6_4_optimization_quality.csv": table_6_4,
}

for name, table in outputs.items():
    table.to_csv(RUN_DIR / name, index=False, encoding="utf-8-sig")

print("Recovered report tables:")
for name, table in outputs.items():
    print(f" - {name}: {len(table)} rows, {len(table.columns)} columns")