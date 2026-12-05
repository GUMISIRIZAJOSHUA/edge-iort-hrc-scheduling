# EdgeVeto: Edge-Native IoRT Scheduling for Non-Compensatory HRC Task Allocation

This package contains the Python source code, synthetic simulation outputs,
derived manuscript tables, figures, experiment configuration, and
documentation supporting the study:

**[Insert final manuscript title here]**

## Study purpose

The study compares a proposed edge-native Internet of Robotic Things (IoRT)
architecture with a Centralized Digital-Twin Networked-Control System
(Centralized DT-NCS) baseline for human-state-aware, non-compensatory
human-robot collaborative task allocation under defined communication
conditions. A component ablation then isolates the effects of edge-local
execution, hard versus weighted constraint treatment, and uncertainty-aware
versus point-estimate worker-state screening.

The study is simulation-based. All worker-state inputs, fatigue-related
variables, ergonomic-risk indicators, task outcomes, and network conditions
are synthetic or simulation-derived. This package does not contain
human-participant data, clinical measurements, physical robot-control logs,
industrial-network traces, or functional-safety validation records.

## Experimental design

Shared settings
- Task scales: K = 8, 20, 50, and 100 (4, 4, 6, and 8 agents, split equally
  between simulated operators and collaborative robots)
- Replications: 50 per condition
- Root random seed: 101
- Task instances are generated from a common-input seed (root seed, task
  scale, scenario, replication), so the architecture comparison and the
  ablation use the same task instances. Stochastic seeds (observation noise,
  communication draws, GA search) are specific to each architecture or variant.
- Full parameters: documentation/experiment_config.json

Architecture comparison (Sections 6.1-6.5)
- Centralized DT-NCS versus proposed edge-native IoRT
- 250 simulated trials per architecture-task-scale row when averaged across
  the five network scenarios

Component ablation (Sections 6.6-6.8)
- Five variants: Centralized H+U, Edge W+P, Edge H+P, Edge W+U, Full edge H+U
  (H = hard, W = weighted, P = point estimate, U = uncertainty-aware)
- 5 variants x 4 scales x 5 scenarios x 50 replications = 5,000 trials
  (1,000 per variant)
- Full run (PILOT_MODE = False); run identifier 20261001_191651

## Communication scenarios

1. Baseline: 0% packet loss, 0 ms jitter, 45 ms modeled baseline delay.
2. 30% packet loss: 30% packet loss, 100 ms jitter, 45 ms modeled baseline delay.
3. 50% packet loss: 50% packet loss, 250 ms jitter, 45 ms modeled baseline delay.
4. 15-s blackout: 100% packet loss from 30 s for 15 s.
5. 30-s blackout: 100% packet loss from 30 s for 30 s.

## Hard-constraint thresholds

- Fatigue warning threshold: 0.48
- Fatigue critical threshold: 0.58
- Ergonomic-risk warning threshold: 2.60
- Ergonomic-risk critical threshold: 3.20
- Minimum feature-quality threshold: 0.55
- Maximum state age: 250 ms
- Minimum proximity threshold: 0.25

The full configuration, including genetic-algorithm parameters by task
scale, is stored in documentation/experiment_config.json.

## Package structure

    code/
        run_edge_native_simulation.py       architecture comparison
        run_ablation_experiment.py          component ablation
        generate_results_artifacts.py       ablation tables and figures
        verify_ablation.py                  ablation checks
        recover_reports.py
        recover_statistics_and_figures.py

    data_raw/                               architecture comparison
        trial_level_results.csv
        event_level_results.csv
        latency_paired_statistics.csv

    data_derived/                           architecture tables (6.1-6.5)

    figures/                                architecture figures
    scripts/                                architecture figure scripts

    ablation/
        data_raw/ablation_trial_level_results.csv      5,000 rows
        data_derived/                       ablation tables (CSV, XLSX)
        figures/                            ablation figures (PDF, PNG)
        documentation/                      run_metadata.json, manifest

    documentation/
        experiment_config.json

## File-to-manuscript map (ablation)

| Repository file | Manuscript item |
|---|---|
| table_1_overall_method_outcomes.csv | Table [6.6] |
| table_2_safe_schedule_by_scenario.csv | Table [6.7] |
| table_3_paired_effect_estimates.csv | Table [6.8] |
| table_s1_safe_schedule_by_scale_scenario.csv | Supplementary |
| figure_1 / figure_2 / figure_3 | Figure [  ] |
| supplementary_figure_s1 | Supplementary |

In file names, "safe schedule" means model-feasible schedule availability.

## Software requirements

- Python 3.10 or later
- NumPy, pandas, Matplotlib, SciPy

    py -m pip install -r requirements.txt

## Running the simulations

From the package root:

    py code/run_edge_native_simulation.py
    py code/run_ablation_experiment.py

Each script writes result files and metadata to its configured output
directory. Review documentation/experiment_config.json before changing any
parameters.

## Reproducing the manuscript figures

Architecture figures use the derived CSV files:

    py scripts/make_figure_6_1.py   (and the other make_figure scripts)

Ablation tables and figures:

    py code/generate_results_artifacts.py
    py code/verify_ablation.py

## Important interpretation notes

- Blank decision-latency or makespan values mean that the simulation did not
  produce a defined valid decision or schedule under that condition. Missing
  values were not recoded as zero.
- Availability is reported separately from conditional latency or makespan.
- A fallback outcome counts as a returned decision but not as a model-feasible
  schedule.
- Weighted-constraint variants produced a schedule in every trial; this does
  not mean the schedule satisfied the model feasibility conditions.
- Simulation-level fatigue, ergonomic-risk, utility, and constraint outcomes
  are model-defined measures and should not be interpreted as clinical,
  physical-safety, or field-deployment validation.

## License

Code: MIT License. Synthetic data and figures: CC BY 4.0 [confirm with
coauthors, institution, funder, and journal before release].

## Citation

If you use this package, cite the associated manuscript and the archived
repository version/DOI:

[Insert final citation and DOI after archival release.]