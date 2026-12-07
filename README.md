# EdgeVeto: additional experiments

Supplementary code and results for the sensitivity, bursty-loss, weighted-variant and misspecification experiments.

## Contents
- `code/make_v3.py`: generates `run_ablation_experiment_v3.py` from the original experiment script.
- `code/run_ablation_experiment_v3.py`: ablation runner with ergonomic-limit scale and misspecification options.
- `code/run_misspec.bat`, `code/analyze_misspec.py`: misspecification runs and analysis (outputs `misspec_summary.csv`, `misspec_paired.csv`).
- `results/bursty_20261207_173919`: bursty packet-loss run.
- `results/weighted_20261207_200055`: weighted-constraint variants at scale 1.0.
- `results/misspec`: present only after the misspecification runs complete.

## Reproduction
Python version: <fill in>. Seeds: <fill in>. Commands: <fill in>.

## Validation note
At scale 1.5 with no misspecification, the v3 runner matched the original on Strictly_Feasible, Hard_Constraint_Violations and Schedule_Produced; the Schedule field matched 84.75% (cause not confirmed).
