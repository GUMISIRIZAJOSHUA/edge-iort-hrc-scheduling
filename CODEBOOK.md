\# Data Codebook



\## Study factors



| Variable | Definition |

|---|---|

| `K` | Number of tasks in the simulated scheduling instance. Evaluated values are 8, 20, 50, and 100. |

| `Scenario` | Modeled communication condition: Baseline, 30% packet loss, 50% packet loss, 15-s blackout, or 30-s blackout. |

| `Architecture` | Compared configuration: `Centralized DT-NCS` or `Proposed edge-native IoRT`. |

| `Replication` | Identifier for a stochastic simulation replication, where available. |



\## Raw output files



| File | Contents |

|---|---|

| `trial\_level\_results.csv` | Trial-level simulation outcomes across task scales, architectures, communication scenarios, and replications. |

| `event\_level\_results.csv` | Event-level logs and state/communication-related simulation outcomes. |

| `latency\_paired\_statistics.csv` | Paired latency-comparison statistics generated from matched experiment conditions. |



\## Derived data files



| File | Contents |

|---|---|

| `decision\_latency\_availability.csv` | Availability of total-decision-latency outcomes by experiment condition. |

| `Table\_6\_1\_latency.csv` | Latency and latency-availability summary values. |

| `Table\_6\_2\_impairment.csv` | Communication-impairment summary outcomes. |

| `Table\_6\_3\_impairment\_manuscript\_values.csv` | Manuscript-formatted impairment and blackout outcomes. |

| `Table\_6\_4\_resources\_final.csv` | Final computational-resource summary by task scale and architecture. |

| `Table\_6\_4\_resources\_manuscript\_values.csv` | Scenario-level resource summary values used to derive Table 6.4. |

| `Table\_6\_5\_optimization\_final.csv` | Final optimization-quality, safety, and feasibility summary by task scale and architecture. |

| `Table\_6\_5\_optimization\_manuscript\_values.csv` | Scenario-level optimization summary values used to derive Table 6.5. |



\## Key outcome variables



| Variable | Definition |

|---|---|

| `Total\_Decision\_Latency\_ms\_Mean` | Mean total decision latency, in milliseconds, among conditions where a valid decision-latency value was available. |

| `Total\_Decision\_Latency\_ms\_Availability\_pct` | Percentage of evaluated conditions with a defined total-decision-latency value. |

| `State\_Estimation\_Continuity\_pct\_Mean` | Mean percentage of modeled state-estimation continuity. |

| `Production\_Utility` | Model-defined production-utility outcome. |

| `Makespan\_Availability\_pct` | Percentage of evaluated communication-scenario conditions that produced a defined makespan for a valid schedule. |

| `Makespan\_s` | Conditional mean makespan, in seconds, calculated only from available valid-makespan values. |

| `Peak\_Fatigue` | Model-defined peak simulated fatigue indicator. |

| `Ergonomic\_Risk` | Model-defined mean ergonomic-risk indicator. |

| `Hard\_Violations` | Mean number of model-defined hard-constraint violations. |

| `Repair\_Events` | Mean number of schedule-repair actions. |

| `Feasibility\_Rate` | Model-defined hard-constraint feasibility outcome. |

| `Local\_CPU\_ms` | Simulation-process local-state CPU-time measure, in milliseconds. |

| `Local\_Memory\_MB` | Simulation-process local-state memory measure, in MB. |

| `Scheduler\_Memory\_MB` | Simulation-process scheduler-memory measure, in MB. |

| `Throughput\_events\_s` | Feature-processing throughput, in events per second. |

| `GA\_Generations` | Mean number of genetic-algorithm generations. |



\## Missing-value rule



Blank latency or makespan fields indicate that the simulation did not produce a

defined metric under that condition. A blank value is not a zero value.



Availability is reported separately. Conditional latency and makespan summaries

are calculated only from available values.



\## Scope warning



All values in this package are synthetic or simulation-derived. They do not

represent clinical measurements, physical robot-control logs, certified safety

performance, or observed industrial-network behavior.

