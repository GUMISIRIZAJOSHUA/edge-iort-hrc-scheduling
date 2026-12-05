from pathlib import Path
import importlib.util
import pandas as pd

RUN_DIR = Path("output/results/edge_native_simulation_final_20260925_110746")
SCRIPT_PATH = Path("src/run_edge_native_simulation.py")

spec = importlib.util.spec_from_file_location("edge_sim", SCRIPT_PATH)
edge_sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edge_sim)

trials = pd.read_csv(RUN_DIR / "trial_level_results.csv")

edge_sim.RESULTS_DIR = RUN_DIR

stats_df = edge_sim.write_statistics(trials, RUN_DIR)
edge_sim.render_figures(trials, RUN_DIR)

print("Statistics and figures recovered.")
print(f"Statistics rows: {len(stats_df)}")