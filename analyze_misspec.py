import glob, json, os
import numpy as np
import pandas as pd

KEEP = ["edge_full_hard_uncertain", "edge_hard_point"]
frames = []
for d in glob.glob("output/results/edge_native_ablation_full_*"):
    mp, tp = os.path.join(d, "run_metadata.json"), os.path.join(d, "trial_level_results.csv")
    if not (os.path.exists(mp) and os.path.exists(tp)):
        continue
    meta = json.load(open(mp, encoding="utf-8"))
    if "misspec_level" not in meta:
        continue
    t = pd.read_csv(tp)
    t = t[t.Method_Variant.isin(KEEP)].copy()
    t["scale"] = meta["threshold_scale"]
    t["level"] = meta["misspec_level"]
    t["folder"] = os.path.basename(d)
    frames.append(t)

df = pd.concat(frames).sort_values("folder")
keys = ["scale", "level", "K", "Scenario", "Replicate", "Method_Variant"]
df = df.drop_duplicates(keys, keep="last")
df["Est_Safe"] = df.Schedule_Produced * df.Strictly_Feasible
df["Human_Share"] = df.Human_Tasks_Assigned / df.K

summ = (df.groupby(["scale", "level", "Method_Variant"])
        .agg(n=("K", "size"),
             produced_pct=("Schedule_Produced", "mean"),
             est_safe_pct=("Est_Safe", "mean"),
             true_safe_pct=("True_Safe_Schedule", "mean"),
             true_viol_per_trial=("True_Violating_Assignments", "mean"),
             human_share_pct=("Human_Share", "mean"))
        .reset_index())
for c in ["produced_pct", "est_safe_pct", "true_safe_pct", "human_share_pct"]:
    summ[c] = (summ[c] * 100).round(1)
summ["true_viol_per_trial"] = summ["true_viol_per_trial"].round(3)

p = df.pivot_table(index=["scale", "level", "K", "Scenario", "Replicate"],
                   columns="Method_Variant",
                   values=["True_Safe_Schedule", "True_Violating_Assignments"])
rows = []
for (s, lv), g in p.groupby(level=["scale", "level"]):
    ds = (g[("True_Safe_Schedule", "edge_full_hard_uncertain")]
          - g[("True_Safe_Schedule", "edge_hard_point")]) * 100
    dv = (g[("True_Violating_Assignments", "edge_full_hard_uncertain")]
          - g[("True_Violating_Assignments", "edge_hard_point")])
    for name, x in [("true_safe_pp", ds), ("true_viol", dv)]:
        m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
        rows.append({"scale": s, "level": lv, "metric": name, "upper_minus_point": round(m, 3),
                     "ci_lo": round(m - 1.96 * se, 3), "ci_hi": round(m + 1.96 * se, 3), "pairs": len(x)})
paired = pd.DataFrame(rows)

os.makedirs("output", exist_ok=True)
summ.to_csv("output/misspec_summary.csv", index=False)
paired.to_csv("output/misspec_paired.csv", index=False)
print(summ.to_string(index=False))
print()
print(paired.to_string(index=False))