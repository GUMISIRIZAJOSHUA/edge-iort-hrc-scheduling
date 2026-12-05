\# Reproducibility Protocol



\## Purpose



This document describes how to inspect and reproduce the simulation workflow

and manuscript outputs included in this archive.



\## Experimental design



\- Architectures:

&#x20; - Centralized DT-NCS

&#x20; - Proposed edge-native IoRT

\- Task scales: K = 8, 20, 50, and 100.

\- Communication scenarios:

&#x20; 1. Baseline.

&#x20; 2. 30% packet loss with 100 ms jitter.

&#x20; 3. 50% packet loss with 250 ms jitter.

&#x20; 4. 15-s blackout beginning at simulated time 30 s.

&#x20; 5. 30-s blackout beginning at simulated time 30 s.

\- Replications: 50 per architecture–task-scale–scenario condition.

\- Root random seed: 101.

\- Aggregate task-scale/architecture summaries: 250 simulated trials,

&#x20; corresponding to five scenarios and 50 replications per scenario.



The complete configuration is stored in `experiment\_config.json`.



\## Software environment



The package requires Python 3.10 or later and the dependencies listed in

`requirements.txt`.



Install dependencies from the package root:



```bash

py -m pip install -r requirements.txt

```



\## Main simulation command



From the package root, execute:



```bash

py code/run\_edge\_native\_simulation.py

```



The script contains the simulation implementation, model-defined state and

constraint logic, communication-scenario model, stochastic replication logic,

metrics calculation, result export, and paired latency statistics.



\## Expected outputs



The archived outputs are provided in `data\_raw/` and `data\_derived/` for direct

inspection. A complete experiment run should produce equivalent categories of

outputs, including:



\- Trial-level simulation results.

\- Event-level simulation results.

\- Latency availability and paired latency statistics.

\- Communication-impairment summaries.

\- Computational-resource summaries.

\- Optimization-quality, safety-indicator, schedule-availability, repair-event,

&#x20; and feasibility summaries.



Exact filenames can vary if a new timestamped output directory is created.



\## Figure reproduction



The scripts in `scripts/` generate manuscript figures from final derived

summary CSV files:



```bash

py scripts/make\_figure\_6\_1.py

py scripts/make\_figure\_6\_2.py

py scripts/make\_figure\_6\_3.py

py scripts/make\_figure\_6\_4.py

py scripts/make\_figure\_6\_5.py

```



The archived final PNG and PDF versions are included in `figures/`.



\## Completeness checks



Before interpreting or comparing results, verify that:



1\. All task scales are present: 8, 20, 50, and 100.

2\. Both architectures are present in each task-scale group.

3\. All five communication scenarios are present.

4\. Each architecture–task-scale–scenario condition contains 50 replications.

5\. Missing latency and makespan values remain missing and are not converted to

&#x20;  zero.

6\. Availability measures are reported separately from conditional latency,

&#x20;  makespan, and feasibility outcomes.

7\. Final figures are numbered consecutively from Figure 6.1 through Figure 6.5.



\## Interpretation boundaries



This archive supports reproducibility of a synthetic, simulation-based

comparison. It does not validate real physiological sensing, clinical fatigue,

physical robot control, industrial communication performance, functional-safety

compliance, or deployment performance on physical edge hardware.

