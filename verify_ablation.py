import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "ablation" / "data_raw" / "ablation_trial_level_results.csv"
d = pd.read_csv(CSV)

need = ["Method_Variant", "K", "Scenario", "Replicate", "Schedule_Produced",
        "Strictly_Feasible", "Fallback_Activated",
        "Hard_Constraint_Violations", "Total_Decision_Latency_ms"]
missing = [c for c in need if c not in d.columns]
if missing:
    print("Missing columns:", missing)
    print("Available columns:", d.columns.tolist())
    sys.exit(1)

for c in ("Schedule_Produced", "Strictly_Feasible", "Fallback_Activated"):
    d[c] = d[c].astype(str).str.lower().isin(["true", "1", "1.0"])
d["Safe"] = d["Schedule_Produced"] & d["Strictly_Feasible"]

fails = []
def check(name, ok):
    print(("PASS  " if ok else "FAIL  ") + name)
    if not ok:
        fails.append(name)

check("5,000 rows", len(d) == 5000)
check("5 variants", d["Method_Variant"].nunique() == 5)
check("1,000 rows per variant", (d.groupby("Method_Variant").size() == 1000).all())
check("4 task scales (8, 20, 50, 100)", sorted(d["K"].unique()) == [8, 20, 50, 100])
check("5 scenarios", d["Scenario"].nunique() == 5)
cell = d.groupby(["Method_Variant", "K", "Scenario"]).size()
check("50 replications in every cell", (cell == 50).all() and len(cell) == 100)
check("no duplicate trials",
      not d.duplicated(["Method_Variant", "K", "Scenario", "Replicate"]).any())
check("Safe implies schedule produced", (~d["Safe"] | d["Schedule_Produced"]).all())

print("\nAvailability by variant (%)")
print((d.groupby("Method_Variant")[["Safe", "Schedule_Produced",
      "Strictly_Feasible", "Fallback_Activated"]].mean() * 100).round(1))
print("\nAvailability by scenario x variant (%)")
print((d.pivot_table(index="Scenario", columns="Method_Variant",
      values="Safe", aggfunc="mean") * 100).round(1))
print("\nMean violations and latency by variant")
print(d.groupby("Method_Variant")[["Hard_Constraint_Violations",
      "Total_Decision_Latency_ms"]].mean().round(3))

vs = d["Method_Variant"].unique().tolist()
cen = [v for v in vs if "central" in v.lower()]
full = [v for v in vs if "full" in v.lower()]
if cen and full:
    keys = ["K", "Scenario", "Replicate"]
    a = d[d.Method_Variant == full[0]].set_index(keys)
    b = d[d.Method_Variant == cen[0]].set_index(keys)
    j = a.join(b, lsuffix="_f", rsuffix="_c", how="inner")
    diff = (j["Safe_f"].astype(float) - j["Safe_c"].astype(float)) * 100
    m, se = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
    print(f"\nPaired availability difference: {m:.1f} pp, "
          f"95% CI {m-1.96*se:.1f} to {m+1.96*se:.1f}, pairs={len(diff)}")
    lat = (j["Total_Decision_Latency_ms_f"] - j["Total_Decision_Latency_ms_c"])
    lat = lat[np.isfinite(lat)]
    ml, sl = lat.mean(), lat.std(ddof=1) / np.sqrt(len(lat))
    print(f"Paired latency difference: {ml:.1f} ms, "
          f"95% CI {ml-1.96*sl:.1f} to {ml+1.96*sl:.1f}, pairs={len(lat)}")

print("\nRESULT:", "all checks passed" if not fails else f"{len(fails)} check(s) failed")
sys.exit(1 if fails else 0)