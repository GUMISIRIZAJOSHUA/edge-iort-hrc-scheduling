@echo off
set RUN_MODE=standard
set VARIANTS=edge_full_hard_uncertain,edge_hard_point

set THRESHOLD_SCALE=1.3
set MISSPEC_LEVEL=none
py code\run_ablation_experiment_v3.py
set MISSPEC_LEVEL=mild
py code\run_ablation_experiment_v3.py
set MISSPEC_LEVEL=severe
py code\run_ablation_experiment_v3.py

set THRESHOLD_SCALE=1.5
set MISSPEC_LEVEL=mild
py code\run_ablation_experiment_v3.py
set MISSPEC_LEVEL=severe
py code\run_ablation_experiment_v3.py