import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import json
import time
import math
import hashlib
import platform
import subprocess
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["font.size"] = 10
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["figure.dpi"] = 150


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 50
    crossover_rate: float = 0.85
    mutation_rate: float = 0.12
    elitism_count: int = 2
    tournament_size: int = 3
    max_generations: int = 100
    no_improvement_limit: int = 20
    time_budget_ms: float = 1000.0


@dataclass(frozen=True)
class ThresholdConfig:
    fatigue_warning: float = 0.48
    fatigue_critical: float = 0.58
    ergonomic_warning: float = 2.6
    ergonomic_critical: float = 3.2
    quality_min: float = 0.55
    state_age_max_ms: float = 250.0
    proximity_min: float = 0.25


@dataclass(frozen=True)
class NetworkScenario:
    name: str
    packet_loss: float
    jitter_ms: float
    baseline_delay_ms: float
    blackout_start_s: float | None = None
    blackout_duration_s: float = 0.0
    history_mode: bool = False
    bursty: bool = False
    good_loss: float = 0.05
    bad_loss: float = 0.80
    p_good_to_bad: float = 0.05
    p_bad_to_good: float = 0.10
    update_interval_ms: float = 100.0
    history_len: int = 20


ROOT_SEED = 101
N_REPLICATIONS = 50
TASK_SCALES = [8, 20, 50, 100]

SCENARIOS = [
    NetworkScenario("Baseline", 0.00, 0.0, 45.0),
    NetworkScenario("30% packet loss", 0.30, 100.0, 45.0),
    NetworkScenario("50% packet loss", 0.50, 250.0, 45.0),
    NetworkScenario("15-s blackout", 1.00, 0.0, 45.0, blackout_start_s=30.0, blackout_duration_s=15.0),
    NetworkScenario("30-s blackout", 1.00, 0.0, 45.0, blackout_start_s=30.0, blackout_duration_s=30.0),
]
METHOD_VARIANTS = {
    "centralized_hard_uncertain": {
        "architecture": "centralized",
        "state_mode": "upper",
        "human_constraint_mode": "hard",
        "display_name": "Centralized DT-NCS",
    },
    "edge_full_hard_uncertain": {
        "architecture": "edge",
        "state_mode": "upper",
        "human_constraint_mode": "hard",
        "display_name": "Proposed edge-native IoRT",
    },
    "edge_hard_point": {
        "architecture": "edge",
        "state_mode": "point",
        "human_constraint_mode": "hard",
        "display_name": "Edge hard-point",
    },
    "edge_weighted_point": {
        "architecture": "edge",
        "state_mode": "point",
        "human_constraint_mode": "weighted",
        "display_name": "Edge weighted-point",
    },
    "edge_weighted_uncertain": {
        "architecture": "edge",
        "state_mode": "upper",
        "human_constraint_mode": "weighted",
        "display_name": "Edge weighted-uncertain",
    },
}

PILOT_MODE = False
PILOT_TASK_SCALES = [8]
PILOT_SCENARIOS = ["Baseline", "30% packet loss", "15-s blackout"]
PILOT_REPLICATIONS = 5
RUN_MODE = os.environ.get("RUN_MODE", "standard")
_vf = os.environ.get("VARIANTS", "")
if _vf:
    METHOD_VARIANTS = {k: v for k, v in METHOD_VARIANTS.items() if k in _vf.split(",")}
if RUN_MODE == "bursty":
    SCENARIOS = [
        NetworkScenario("Bernoulli 30% (history)", 0.30, 100.0, 45.0, history_mode=True),
        NetworkScenario("Bursty 30% (history)", 0.30, 100.0, 45.0, history_mode=True, bursty=True),
    ]
    PILOT_SCENARIOS = [s.name for s in SCENARIOS]


def draw_consecutive_lost(rng, scenario):
    n = scenario.history_len
    if scenario.bursty:
        pi_bad = scenario.p_good_to_bad / (scenario.p_good_to_bad + scenario.p_bad_to_good)
        state = 1 if rng.random() < pi_bad else 0
        losses = []
        for _ in range(n):
            p = scenario.bad_loss if state == 1 else scenario.good_loss
            losses.append(bool(rng.random() < p))
            if state == 0:
                state = 1 if rng.random() < scenario.p_good_to_bad else 0
            else:
                state = 0 if rng.random() < scenario.p_bad_to_good else 1
    else:
        losses = [bool(x) for x in (rng.random(n) < scenario.packet_loss)]
    run = 0
    for lost in reversed(losses):
        if lost:
            run += 1
        else:
            break
    return run


def variant_settings(method_variant: str) -> dict:
    if method_variant not in METHOD_VARIANTS:
        raise ValueError(f"Unknown method variant: {method_variant}")
    return METHOD_VARIANTS[method_variant]
GA_BY_SCALE = {
    8: GAConfig(max_generations=15, time_budget_ms=150.0),
    20: GAConfig(max_generations=32, time_budget_ms=300.0),
    50: GAConfig(max_generations=65, time_budget_ms=600.0),
    100: GAConfig(max_generations=120, time_budget_ms=1000.0),
}
THRESHOLD_SCALE = float(os.environ.get("THRESHOLD_SCALE", "1.0"))
MISSPEC_LEVEL = os.environ.get("MISSPEC_LEVEL", "none").lower()
MISSPEC_PARAMS = {
    "none": {"bias": 0.0, "hetero": 0.0, "ergo_offset": 0.0},
    "mild": {"bias": 0.04, "hetero": 0.15, "ergo_offset": 0.10},
    "severe": {"bias": 0.10, "hetero": 0.30, "ergo_offset": 0.35},
}
if MISSPEC_LEVEL not in MISSPEC_PARAMS:
    raise ValueError("MISSPEC_LEVEL must be none, mild or severe")
RUN_STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_LABEL = (
    f"edge_native_ablation_{'pilot' if PILOT_MODE else 'full'}"
    f"_scale{THRESHOLD_SCALE:g}"
    + (f"_misspec_{MISSPEC_LEVEL}" if MISSPEC_LEVEL != "none" else "")
)
RESULTS_DIR = (
    Path("output")
    / "results"
    / f"{RUN_LABEL}_{RUN_STAMP}"
)
RESULTS_DIR.mkdir(parents=True, exist_ok=False)
active_task_scales = PILOT_TASK_SCALES if PILOT_MODE else TASK_SCALES
active_scenarios = [
    scenario
    for scenario in SCENARIOS
    if not PILOT_MODE or scenario.name in PILOT_SCENARIOS
]
active_replications = PILOT_REPLICATIONS if PILOT_MODE else N_REPLICATIONS

run_metadata = {
    "run_timestamp": RUN_STAMP,
    "run_label": RUN_LABEL,
    "pilot_mode": PILOT_MODE,
    "n_replications": active_replications,
    "task_scales": active_task_scales,
    "scenarios": [scenario.name for scenario in active_scenarios],
    "method_variants": list(METHOD_VARIANTS.keys()),
    "threshold_scale": THRESHOLD_SCALE,
    "misspec_level": MISSPEC_LEVEL,
}
with open(RESULTS_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
    json.dump(run_metadata, f, indent=2)

THRESHOLD_SCALE = float(os.environ.get("THRESHOLD_SCALE", "1.0"))
_s = THRESHOLD_SCALE
THRESHOLDS = ThresholdConfig(
    fatigue_warning=0.48 * _s,
    fatigue_critical=0.58 * _s,
    ergonomic_warning=2.6 * _s,
    ergonomic_critical=3.2 * _s,
    quality_min=min(0.99, 0.55 / _s),
    state_age_max_ms=250.0 * _s,
    proximity_min=0.25,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_seed(*parts) -> int:
    text = "|".join(map(str, parts))
    return int(sha256_text(text)[:16], 16) % (2**63 - 1)


def normal_ci(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, mean, mean
    sd = float(np.std(values, ddof=1))
    sem = sd / math.sqrt(n)
    crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)
    return mean, mean - crit * sem, mean + crit * sem


def summarize_mean_sd(values: pd.Series) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) == 0:
        return "N/A"
    if len(values) == 1:
        return f"{values.iloc[0]:.2f}"
    return f"{values.mean():.2f} ± {values.std(ddof=1):.2f}"


def paired_test(edge: np.ndarray, central: np.ndarray) -> dict:
    edge = np.asarray(edge, dtype=float)
    central = np.asarray(central, dtype=float)
    d = central - edge
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = mean_d / sd_d if sd_d > 0 else np.nan

    if n >= 3 and stats.shapiro(d).pvalue >= 0.05:
        test = stats.ttest_rel(central, edge)
        _, ci_lo, ci_hi = normal_ci(d)
        return {
            "test": "Paired t-test",
            "statistic": float(test.statistic),
            "p_value": float(test.pvalue),
            "effect_size_dz": float(dz),
            "difference_mean": mean_d,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
        }

    test = stats.wilcoxon(central, edge, zero_method="wilcox", alternative="two-sided")
    return {
        "test": "Wilcoxon signed-rank",
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "effect_size_dz": float(dz),
        "difference_mean": mean_d,
        "ci_low": np.nan,
        "ci_high": np.nan,
    }


def agent_count_for_scale(K: int) -> int:
    return 4 if K in (8, 20) else (6 if K == 50 else 8)


def human_count_for_scale(K: int) -> int:
    return agent_count_for_scale(K) // 2


def gaussian_latency(rng: np.random.Generator, base_ms: float, jitter_ms: float) -> float:
    if jitter_ms <= 0:
        return max(0.1, rng.normal(base_ms, max(0.2, base_ms * 0.04)))
    sigma = max(1.0, jitter_ms / 3.0)
    return max(0.1, rng.normal(base_ms, sigma))


def is_blackout(scenario: NetworkScenario, current_time_s: float) -> bool:
    if scenario.blackout_start_s is None:
        return False
    return scenario.blackout_start_s <= current_time_s < (
        scenario.blackout_start_s + scenario.blackout_duration_s
    )


def generate_task_instance(K: int, rng: np.random.Generator) -> dict:
    n_agents = agent_count_for_scale(K)
    n_humans = human_count_for_scale(K)

    durations = rng.uniform(25.0, 110.0, size=(K, n_agents))
    eligibility = rng.random((K, n_agents)) > 0.20

    for k in range(K):
        if not np.any(eligibility[k]):
            eligibility[k, rng.integers(0, n_agents)] = True

    task_demand = rng.uniform(0.20, 0.95, size=K)
    ergonomic_demand = rng.uniform(0.4, 3.3, size=K)
    quality_risk = rng.uniform(0.02, 0.20, size=K)
    energy = rng.uniform(0.10, 1.00, size=K)

    predecessors = [[] for _ in range(K)]
    for k in range(1, K):
        if rng.random() < 0.55:
            max_preds = min(3, k)
            n_preds = int(rng.integers(1, max_preds + 1))
            predecessors[k] = sorted(rng.choice(np.arange(k), size=n_preds, replace=False).tolist())

    return {
        "K": K,
        "n_agents": n_agents,
        "n_humans": n_humans,
        "durations": durations,
        "eligibility": eligibility,
        "task_demand": task_demand,
        "ergonomic_demand": ergonomic_demand,
        "quality_risk": quality_risk,
        "energy": energy,
        "predecessors": predecessors,
    }


def generate_worker_state(instance: dict, rng: np.random.Generator, thresholds: ThresholdConfig) -> dict:
    n_humans = instance["n_humans"]

    alpha = rng.uniform(0.028, 0.055, size=n_humans)
    beta = rng.uniform(0.008, 0.025, size=n_humans)
    gamma = rng.uniform(0.015, 0.035, size=n_humans)

    latent_fatigue = rng.uniform(0.12, 0.35, size=n_humans)
    prior_mean = np.clip(latent_fatigue + rng.normal(0.0, 0.05, size=n_humans), 0.0, 1.0)
    prior_var = rng.uniform(0.015, 0.040, size=n_humans)

    feature_quality = rng.uniform(0.75, 1.0, size=n_humans)
    feature_age = rng.uniform(5.0, 40.0, size=n_humans)
    proximity = rng.uniform(0.35, 0.85, size=n_humans)

    return {
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "latent_fatigue": latent_fatigue,
        "prior_mean": prior_mean,
        "prior_var": prior_var,
        "feature_quality": feature_quality,
        "feature_age": feature_age,
        "proximity": proximity,
        "thresholds": thresholds,
    }


def bayesian_update(
    prior_mean: float,
    prior_var: float,
    observation: float,
    observation_var: float,
) -> tuple[float, float]:
    gain = prior_var / (prior_var + observation_var)
    posterior_mean = prior_mean + gain * (observation - prior_mean)
    posterior_var = (1.0 - gain) * prior_var
    return float(np.clip(posterior_mean, 0.0, 1.0)), float(max(posterior_var, 1e-6))


def estimate_worker_states(
    instance: dict,
    worker_state: dict,
    rng: np.random.Generator,
    scenario: NetworkScenario,
    architecture: str,
    current_time_s: float,
    consecutive_lost: int | None = None,
) -> dict:
    n_humans = instance["n_humans"]
    thresholds = worker_state["thresholds"]

    posterior_mean = np.zeros(n_humans)
    posterior_sd = np.zeros(n_humans)
    ergonomic_risk = np.zeros(n_humans)
    quality = worker_state["feature_quality"].copy()
    age = worker_state["feature_age"].copy()
    proximity = worker_state["proximity"].copy()

    blackout = is_blackout(scenario, current_time_s)

    for i in range(n_humans):
        base_latent = worker_state["latent_fatigue"][i]

        local_noise = rng.normal(0.0, 0.045)
        observation = np.clip(base_latent + local_noise - worker_state.get("sensor_bias", 0.0), 0.0, 1.0)

        if architecture == "centralized":
            if blackout:
                age[i] += scenario.blackout_duration_s * 1000.0
                quality[i] = 0.0
            else:
                if consecutive_lost is not None:
                    age[i] += consecutive_lost * scenario.update_interval_ms
                    quality[i] *= float(np.clip(1.0 - 0.12 * consecutive_lost, 0.25, 1.0))
                delivered = True if consecutive_lost is not None else (rng.random() >= scenario.packet_loss)
                if not delivered:
                    age[i] += rng.uniform(180.0, 600.0)
                    quality[i] *= rng.uniform(0.25, 0.70)
                else:
                    network_delay = gaussian_latency(rng, scenario.baseline_delay_ms, scenario.jitter_ms)
                    age[i] += network_delay
                    quality[i] *= np.clip(1.0 - network_delay / 2500.0, 0.25, 1.0)
        else:
            local_delay = rng.uniform(1.0, 4.0)
            age[i] += local_delay
            quality[i] *= rng.uniform(0.96, 1.0)

        obs_var = 0.025 + (1.0 - quality[i]) * 0.10 + min(age[i] / 4000.0, 0.10)
        mean, var = bayesian_update(
            worker_state["prior_mean"][i],
            worker_state["prior_var"][i],
            observation,
            obs_var,
        )

        posterior_mean[i] = mean
        posterior_sd[i] = math.sqrt(var)

        demand_proxy = np.mean(instance["task_demand"])
        ergonomic_risk[i] = np.clip(
            1.0 + 3.0 * demand_proxy + 1.8 * mean + rng.normal(0.0, 0.18),
            0.0,
            5.0,
        )

    upper_fatigue = np.clip(posterior_mean + 1.645 * posterior_sd, 0.0, 1.0)
    upper_ergonomic = np.clip(ergonomic_risk + 0.20, 0.0, 5.0)

    veto = (
        (upper_fatigue >= thresholds.fatigue_critical)
        | (upper_ergonomic >= thresholds.ergonomic_critical)
        | (quality < thresholds.quality_min)
        | (age > thresholds.state_age_max_ms)
        | (proximity <= thresholds.proximity_min)
    )

    return {
        "fatigue_mean": posterior_mean,
        "fatigue_sd": posterior_sd,
        "fatigue_upper": upper_fatigue,
        "ergonomic_risk": ergonomic_risk,
        "ergonomic_upper": upper_ergonomic,
        "quality": quality,
        "age": age,
        "proximity": proximity,
        "veto": veto,
        "blackout": blackout,
    }


def predicted_worker_cost(
    task_idx: int,
    human_idx: int,
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
) -> tuple[bool, float, float]:
    task_demand = instance["task_demand"][task_idx]
    ergonomic_demand = instance["ergonomic_demand"][task_idx]

    predicted_fatigue = estimates["fatigue_upper"][human_idx] + 0.12 * task_demand
    predicted_ergonomic = estimates["ergonomic_upper"][human_idx] + 0.35 * ergonomic_demand

    feasible = (
        predicted_fatigue <= thresholds.fatigue_warning
        and predicted_ergonomic <= thresholds.ergonomic_warning
        and not estimates["veto"][human_idx]
    )
    return feasible, float(predicted_fatigue), float(predicted_ergonomic)


def repair_chromosome(
    chromosome: np.ndarray,
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    repaired = chromosome.copy()
    K = instance["K"]
    n_agents = instance["n_agents"]
    n_humans = instance["n_humans"]

    for k in range(K):
        assigned = int(repaired[k])
        feasible_agents = []

        for q in range(n_agents):
            if not instance["eligibility"][k, q]:
                continue

            if q < n_humans:
                ok, _, _ = predicted_worker_cost(k, q, instance, estimates, thresholds)
                if not ok:
                    continue

            feasible_agents.append(q)

        if not feasible_agents:
            repaired[k] = -1
        elif assigned not in feasible_agents:
            repaired[k] = int(rng.choice(feasible_agents))

    return repaired


def evaluate_chromosome(
    chromosome: np.ndarray,
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
) -> dict:
    K = instance["K"]
    n_agents = instance["n_agents"]
    n_humans = instance["n_humans"]

    if np.any(chromosome < 0):
        return {
            "fitness": -1e9,
            "feasible": False,
            "makespan": np.inf,
            "utility": 0.0,
            "peak_fatigue": 1.0,
            "mean_ergonomic": 5.0,
            "violations": int(np.sum(chromosome < 0)),
            "repair_events": 0,
            "completion_times": np.full(K, np.inf),
        }

    agent_available = np.zeros(n_agents)
    completion = np.zeros(K)
    final_fatigue = estimates["fatigue_upper"].copy()
    ergonomic_values = []
    energy_total = 0.0
    quality_penalty = 0.0
    violations = 0

    task_order = list(range(K))

    for k in task_order:
        q = int(chromosome[k])

        pred_done = 0.0
        if instance["predecessors"][k]:
            pred_done = max(completion[p] for p in instance["predecessors"][k])

        start = max(agent_available[q], pred_done)
        duration = instance["durations"][k, q]
        end = start + duration

        if q < n_humans:
            feasible, pred_fatigue, pred_ergo = predicted_worker_cost(
                k, q, instance, estimates, thresholds
            )
            if not feasible:
                violations += 1
            final_fatigue[q] = max(final_fatigue[q], pred_fatigue)
            ergonomic_values.append(pred_ergo)
        else:
            ergonomic_values.append(0.8 + 0.25 * instance["ergonomic_demand"][k])

        energy_total += instance["energy"][k] * (1.0 if q < n_humans else 1.25)
        quality_penalty += instance["quality_risk"][k] * (1.05 if q < n_humans else 0.85)

        completion[k] = end
        agent_available[q] = end

    makespan = float(np.max(completion))
    peak_fatigue = float(np.max(final_fatigue))
    mean_ergonomic = float(np.mean(ergonomic_values))

    if violations > 0:
        return {
            "fitness": -1e8 - 1e6 * violations,
            "feasible": False,
            "makespan": makespan,
            "utility": 0.0,
            "peak_fatigue": peak_fatigue,
            "mean_ergonomic": mean_ergonomic,
            "violations": violations,
            "repair_events": 0,
            "completion_times": completion,
        }

    makespan_ref = max(1.0, K * 95.0 / max(1, n_agents))
    energy_ref = max(1.0, K * 1.25)
    quality_ref = max(1.0, K * 0.20)

    d_prod = np.clip(1.0 - makespan / (2.5 * makespan_ref), 0.0, 1.0)
    d_qual = np.clip(1.0 - quality_penalty / quality_ref, 0.0, 1.0)
    d_energy = np.clip(1.0 - energy_total / (2.0 * energy_ref), 0.0, 1.0)

    loads = np.bincount(chromosome, minlength=n_agents)
    load_cv = float(np.std(loads) / max(np.mean(loads), 1e-9))
    d_balance = np.clip(1.0 - load_cv, 0.0, 1.0)

    utility = 0.45 * d_prod + 0.20 * d_qual + 0.15 * d_energy + 0.20 * d_balance

    return {
        "fitness": float(utility),
        "feasible": True,
        "makespan": makespan,
        "utility": float(utility),
        "peak_fatigue": peak_fatigue,
        "mean_ergonomic": mean_ergonomic,
        "violations": 0,
        "repair_events": 0,
        "completion_times": completion,
    }


def tournament_select(
    population: list[np.ndarray],
    scores: np.ndarray,
    rng: np.random.Generator,
    tournament_size: int,
) -> np.ndarray:
    idx = rng.choice(len(population), size=tournament_size, replace=False)
    best = idx[np.argmax(scores[idx])]
    return population[int(best)].copy()


def crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    K = len(parent_a)
    if K < 2:
        return parent_a.copy(), parent_b.copy()
    cut = int(rng.integers(1, K))
    child_a = np.concatenate([parent_a[:cut], parent_b[cut:]])
    child_b = np.concatenate([parent_b[:cut], parent_a[cut:]])
    return child_a, child_b


def mutate(
    chromosome: np.ndarray,
    n_agents: int,
    rng: np.random.Generator,
    mutation_rate: float,
) -> np.ndarray:
    child = chromosome.copy()
    for k in range(len(child)):
        if rng.random() < mutation_rate:
            child[k] = int(rng.integers(0, n_agents))
    return child


def solve_noncompensatory_ga(
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
    config: GAConfig,
    rng: np.random.Generator,
) -> dict:
    start = time.perf_counter()
    K = instance["K"]
    n_agents = instance["n_agents"]

    population = []
    repair_count = 0

    for _ in range(config.population_size):
        raw = rng.integers(0, n_agents, size=K)
        repaired = repair_chromosome(raw, instance, estimates, thresholds, rng)
        repair_count += int(np.sum(raw != repaired))
        population.append(repaired)

    best_eval = None
    best_chromosome = None
    no_improve = 0
    generations = 0

    for generation in range(config.max_generations):
        evaluations = [
            evaluate_chromosome(ch, instance, estimates, thresholds)
            for ch in population
        ]
        scores = np.array([e["fitness"] for e in evaluations], dtype=float)

        best_idx = int(np.argmax(scores))
        current_best = evaluations[best_idx]

        if best_eval is None or current_best["fitness"] > best_eval["fitness"]:
            best_eval = current_best
            best_chromosome = population[best_idx].copy()
            no_improve = 0
        else:
            no_improve += 1

        generations = generation + 1

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if no_improve >= config.no_improvement_limit or elapsed_ms >= config.time_budget_ms:
            break

        elite_idx = np.argsort(scores)[-config.elitism_count:]
        new_population = [population[int(i)].copy() for i in elite_idx]

        while len(new_population) < config.population_size:
            p1 = tournament_select(population, scores, rng, config.tournament_size)
            p2 = tournament_select(population, scores, rng, config.tournament_size)

            if rng.random() < config.crossover_rate:
                c1, c2 = crossover(p1, p2, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1 = mutate(c1, n_agents, rng, config.mutation_rate)
            c2 = mutate(c2, n_agents, rng, config.mutation_rate)

            r1 = repair_chromosome(c1, instance, estimates, thresholds, rng)
            r2 = repair_chromosome(c2, instance, estimates, thresholds, rng)

            repair_count += int(np.sum(c1 != r1)) + int(np.sum(c2 != r2))

            new_population.append(r1)
            if len(new_population) < config.population_size:
                new_population.append(r2)

        population = new_population

    ga_ms = (time.perf_counter() - start) * 1000.0

    if best_eval is None or not best_eval["feasible"]:
        return {
            "feasible": False,
            "fallback": True,
            "utility": 0.0,
            "makespan": np.nan,
            "peak_fatigue": float(np.max(estimates["fatigue_upper"])),
            "mean_ergonomic": float(np.mean(estimates["ergonomic_upper"])),
            "violations": int(np.sum(estimates["veto"])),
            "repair_events": repair_count,
            "ga_generations": generations,
            "ga_ms": ga_ms,
            "schedule": None,
        }

    return {
        "feasible": True,
        "fallback": False,
        "utility": best_eval["utility"],
        "makespan": best_eval["makespan"],
        "peak_fatigue": best_eval["peak_fatigue"],
        "mean_ergonomic": best_eval["mean_ergonomic"],
        "violations": best_eval["violations"],
        "repair_events": repair_count,
        "ga_generations": generations,
        "ga_ms": ga_ms,
        "schedule": best_chromosome.tolist(),
    }

def selected_state_arrays(estimates: dict, state_mode: str) -> tuple[np.ndarray, np.ndarray]:
    if state_mode == "upper":
        return estimates["fatigue_upper"], estimates["ergonomic_upper"]
    if state_mode == "point":
        return estimates["fatigue_mean"], estimates["ergonomic_risk"]
    raise ValueError(f"Unknown state mode: {state_mode}")


def ablation_worker_cost(
    task_idx: int,
    human_idx: int,
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
    state_mode: str,
) -> tuple[bool, float, float]:
    fatigue_state, ergonomic_state = selected_state_arrays(estimates, state_mode)

    predicted_fatigue = fatigue_state[human_idx] + 0.12 * instance["task_demand"][task_idx]
    predicted_ergonomic = (
        ergonomic_state[human_idx] + 0.35 * instance["ergonomic_demand"][task_idx]
    )

    feasible = (
        predicted_fatigue <= thresholds.fatigue_warning
        and predicted_ergonomic <= thresholds.ergonomic_warning
        and estimates["quality"][human_idx] >= thresholds.quality_min
        and estimates["age"][human_idx] <= thresholds.state_age_max_ms
        and estimates["proximity"][human_idx] > thresholds.proximity_min
    )

    return feasible, float(predicted_fatigue), float(predicted_ergonomic)


def ablation_repair_chromosome(
    chromosome: np.ndarray,
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
    rng: np.random.Generator,
    state_mode: str,
    human_constraint_mode: str,
) -> np.ndarray:
    repaired = chromosome.copy()
    K = instance["K"]
    n_agents = instance["n_agents"]
    n_humans = instance["n_humans"]

    for k in range(K):
        assigned = int(repaired[k])
        feasible_agents = []

        for q in range(n_agents):
            if not instance["eligibility"][k, q]:
                continue

            if human_constraint_mode == "hard" and q < n_humans:
                ok, _, _ = ablation_worker_cost(
                    k, q, instance, estimates, thresholds, state_mode
                )
                if not ok:
                    continue

            feasible_agents.append(q)

        if not feasible_agents:
            repaired[k] = -1
        elif assigned not in feasible_agents:
            repaired[k] = int(rng.choice(feasible_agents))

    return repaired


def ablation_evaluate_chromosome(
    chromosome: np.ndarray,
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
    state_mode: str,
    human_constraint_mode: str,
) -> dict:
    K = instance["K"]
    n_agents = instance["n_agents"]
    n_humans = instance["n_humans"]

    if np.any(chromosome < 0):
        return {
            "fitness": -1e9,
            "feasible": False,
            "makespan": np.inf,
            "utility": 0.0,
            "peak_fatigue": 1.0,
            "mean_ergonomic": 5.0,
            "violations": int(np.sum(chromosome < 0)),
            "repair_events": 0,
            "completion_times": np.full(K, np.inf),
        }

    fatigue_state, ergonomic_state = selected_state_arrays(estimates, state_mode)
    agent_available = np.zeros(n_agents)
    completion = np.zeros(K)
    final_fatigue = fatigue_state.copy()
    ergonomic_values = []
    energy_total = 0.0
    quality_penalty = 0.0
    violations = 0
    human_penalty = 0.0

    for k in range(K):
        q = int(chromosome[k])
        predecessor_done = (
            max(completion[p] for p in instance["predecessors"][k])
            if instance["predecessors"][k]
            else 0.0
        )
        start = max(agent_available[q], predecessor_done)
        end = start + instance["durations"][k, q]

        if q < n_humans:
            ok, pred_fatigue, pred_ergo = ablation_worker_cost(
                k, q, instance, estimates, thresholds, state_mode
            )
            final_fatigue[q] = max(final_fatigue[q], pred_fatigue)
            ergonomic_values.append(pred_ergo)

            fatigue_excess = max(0.0, pred_fatigue - thresholds.fatigue_warning)
            ergonomic_excess = max(
                0.0,
                pred_ergo - thresholds.ergonomic_warning,
            )
            quality_deficit = max(
                0.0,
                thresholds.quality_min - estimates["quality"][q],
            )
            age_excess = max(
                0.0,
                estimates["age"][q] / thresholds.state_age_max_ms - 1.0,
            )
            proximity_deficit = max(
                0.0,
                thresholds.proximity_min - estimates["proximity"][q],
            )
            human_penalty += (
                0.35 * fatigue_excess
                + 0.25 * ergonomic_excess / max(thresholds.ergonomic_warning, 1e-9)
                + 0.15 * quality_deficit
                + 0.15 * min(age_excess, 1.0)
                + 0.10 * proximity_deficit / max(thresholds.proximity_min, 1e-9)
            )

            if human_constraint_mode == "hard" and not ok:
                violations += 1
        else:
            ergonomic_values.append(0.8 + 0.25 * instance["ergonomic_demand"][k])

        energy_total += instance["energy"][k] * (1.0 if q < n_humans else 1.25)
        quality_penalty += instance["quality_risk"][k] * (1.05 if q < n_humans else 0.85)
        completion[k] = end
        agent_available[q] = end

    makespan = float(np.max(completion))
    peak_fatigue = float(np.max(final_fatigue))
    mean_ergonomic = float(np.mean(ergonomic_values))

    if human_constraint_mode == "hard" and violations > 0:
        return {
            "fitness": -1e8 - 1e6 * violations,
            "feasible": False,
            "makespan": makespan,
            "utility": 0.0,
            "peak_fatigue": peak_fatigue,
            "mean_ergonomic": mean_ergonomic,
            "violations": violations,
            "repair_events": 0,
            "completion_times": completion,
        }

    makespan_ref = max(1.0, K * 95.0 / max(1, n_agents))
    energy_ref = max(1.0, K * 1.25)
    quality_ref = max(1.0, K * 0.20)

    d_prod = np.clip(1.0 - makespan / (2.5 * makespan_ref), 0.0, 1.0)
    d_qual = np.clip(1.0 - quality_penalty / quality_ref, 0.0, 1.0)
    d_energy = np.clip(1.0 - energy_total / (2.0 * energy_ref), 0.0, 1.0)

    loads = np.bincount(chromosome, minlength=n_agents)
    load_cv = float(np.std(loads) / max(np.mean(loads), 1e-9))
    d_balance = np.clip(1.0 - load_cv, 0.0, 1.0)

    base_utility = (
        0.45 * d_prod
        + 0.20 * d_qual
        + 0.15 * d_energy
        + 0.20 * d_balance
    )

    if human_constraint_mode == "weighted":
        utility = max(0.0, base_utility - human_penalty)
        violations = int(human_penalty > 0.0)
    else:
        utility = base_utility

    return {
        "fitness": float(utility),
        "feasible": True,
        "makespan": makespan,
        "utility": float(utility),
        "peak_fatigue": peak_fatigue,
        "mean_ergonomic": mean_ergonomic,
        "violations": int(violations),
        "repair_events": 0,
        "completion_times": completion,
    }


def solve_ablation_ga(
    instance: dict,
    estimates: dict,
    thresholds: ThresholdConfig,
    config: GAConfig,
    rng: np.random.Generator,
    state_mode: str,
    human_constraint_mode: str,
) -> dict:
    start = time.perf_counter()
    K = instance["K"]
    n_agents = instance["n_agents"]
    population = []
    repair_count = 0

    for _ in range(config.population_size):
        raw = rng.integers(0, n_agents, size=K)
        repaired = ablation_repair_chromosome(
            raw,
            instance,
            estimates,
            thresholds,
            rng,
            state_mode,
            human_constraint_mode,
        )
        repair_count += int(np.sum(raw != repaired))
        population.append(repaired)

    best_eval = None
    best_chromosome = None
    no_improve = 0
    generations = 0

    for generation in range(config.max_generations):
        evaluations = [
            ablation_evaluate_chromosome(
                chromosome,
                instance,
                estimates,
                thresholds,
                state_mode,
                human_constraint_mode,
            )
            for chromosome in population
        ]
        scores = np.asarray([evaluation["fitness"] for evaluation in evaluations])
        best_idx = int(np.argmax(scores))
        current_best = evaluations[best_idx]

        if best_eval is None or current_best["fitness"] > best_eval["fitness"]:
            best_eval = current_best
            best_chromosome = population[best_idx].copy()
            no_improve = 0
        else:
            no_improve += 1

        generations = generation + 1
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if no_improve >= config.no_improvement_limit or elapsed_ms >= config.time_budget_ms:
            break

        elite_idx = np.argsort(scores)[-config.elitism_count:]
        new_population = [population[int(i)].copy() for i in elite_idx]

        while len(new_population) < config.population_size:
            parent_a = tournament_select(
                population,
                scores,
                rng,
                config.tournament_size,
            )
            parent_b = tournament_select(
                population,
                scores,
                rng,
                config.tournament_size,
            )

            if rng.random() < config.crossover_rate:
                child_a, child_b = crossover(parent_a, parent_b, rng)
            else:
                child_a, child_b = parent_a.copy(), parent_b.copy()

            child_a = mutate(child_a, n_agents, rng, config.mutation_rate)
            child_b = mutate(child_b, n_agents, rng, config.mutation_rate)

            repaired_a = ablation_repair_chromosome(
                child_a,
                instance,
                estimates,
                thresholds,
                rng,
                state_mode,
                human_constraint_mode,
            )
            repaired_b = ablation_repair_chromosome(
                child_b,
                instance,
                estimates,
                thresholds,
                rng,
                state_mode,
                human_constraint_mode,
            )
            repair_count += int(np.sum(child_a != repaired_a))
            repair_count += int(np.sum(child_b != repaired_b))

            new_population.append(repaired_a)
            if len(new_population) < config.population_size:
                new_population.append(repaired_b)

        population = new_population

    ga_ms = (time.perf_counter() - start) * 1000.0
    fatigue_state, ergonomic_state = selected_state_arrays(estimates, state_mode)

    if best_eval is None or not best_eval["feasible"]:
        return {
            "feasible": False,
            "fallback": True,
            "utility": 0.0,
            "makespan": np.nan,
            "peak_fatigue": float(np.max(fatigue_state)),
            "mean_ergonomic": float(np.mean(ergonomic_state)),
            "violations": int(np.sum(estimates["veto"])),
            "repair_events": repair_count,
            "ga_generations": generations,
            "ga_ms": ga_ms,
            "schedule": None,
        }

    return {
        "feasible": True,
        "fallback": False,
        "utility": best_eval["utility"],
        "makespan": best_eval["makespan"],
        "peak_fatigue": best_eval["peak_fatigue"],
        "mean_ergonomic": best_eval["mean_ergonomic"],
        "violations": best_eval["violations"],
        "repair_events": repair_count,
        "ga_generations": generations,
        "ga_ms": ga_ms,
        "schedule": best_chromosome.tolist(),
    }
def count_tasks_without_admissible_agent(instance, estimates, state_mode):
    n = 0
    for k in range(instance["K"]):
        found = False
        for q in range(instance["n_agents"]):
            if not instance["eligibility"][k, q]:
                continue
            if q < instance["n_humans"]:
                ok, _, _ = ablation_worker_cost(
                    k, q, instance, estimates, THRESHOLDS, state_mode
                )
                if not ok:
                    continue
            found = True
            break
        if not found:
            n += 1
    return n


def run_ablation_trial(
    K: int,
    scenario: NetworkScenario,
    replicate: int,
    method_variant: str,
    root_seed: int,
) -> tuple[dict, list[dict]]:
    settings = variant_settings(method_variant)
    architecture = settings["architecture"]
    state_mode = settings["state_mode"]
    human_constraint_mode = settings["human_constraint_mode"]

    seed_key = "history" if scenario.history_mode else scenario.name
    common_seed = stable_seed(
        root_seed, K, seed_key, replicate, "common_inputs"
    )
    method_seed = stable_seed(
        root_seed, K, seed_key, replicate, method_variant, "method"
    )

    common_rng = np.random.default_rng(common_seed)
    method_rng = np.random.default_rng(method_seed)

    instance = generate_task_instance(K, common_rng)
    worker_state = generate_worker_state(instance, common_rng, THRESHOLDS)
    _mp = MISSPEC_PARAMS[MISSPEC_LEVEL]
    _mrng = np.random.default_rng(stable_seed(root_seed, K, seed_key, replicate, "misspec"))
    _nh = instance["n_humans"]
    _hetero = _mrng.normal(0.0, _mp["hetero"], size=_nh)
    _eoff = _mp["ergo_offset"] * _mrng.uniform(0.5, 1.5, size=_nh)
    true_fatigue = np.clip(worker_state["latent_fatigue"] * (1.0 + _hetero), 0.0, 1.0)
    true_ergo = np.clip(1.0 + 3.0 * float(np.mean(instance["task_demand"])) + 1.8 * true_fatigue + _eoff, 0.0, 5.0)
    if MISSPEC_LEVEL != "none":
        worker_state["latent_fatigue"] = true_fatigue.copy()
        worker_state["sensor_bias"] = _mp["bias"]

    current_time_s = (
        scenario.blackout_start_s + scenario.blackout_duration_s / 2.0
        if scenario.blackout_start_s is not None
        else 0.0
    )

    consecutive_lost = None
    if scenario.history_mode:
        consecutive_lost = draw_consecutive_lost(
            np.random.default_rng(
                stable_seed(root_seed, K, scenario.name, replicate, "loss_history")
            ),
            scenario,
        )
    estimates = estimate_worker_states(
        instance,
        worker_state,
        method_rng,
        scenario,
        architecture,
        current_time_s,
        consecutive_lost=consecutive_lost,
    )

    sync_start = time.perf_counter()
    sync_ms, protective_latency_ms, central_unavailable = architecture_latency(
        architecture,
        scenario,
        estimates,
        method_rng,
        current_time_s,
        consecutive_lost=consecutive_lost,
    )
    local_state_processing_ms = (time.perf_counter() - sync_start) * 1000.0

    constraint_start = time.perf_counter()
    constraint_eval_ms = (time.perf_counter() - constraint_start) * 1000.0
    constraint_eval_ms += (
        0.10 * K * instance["n_agents"] + method_rng.uniform(0.5, 1.5)
    )

    if architecture == "centralized" and central_unavailable:
        fatigue_state, ergonomic_state = selected_state_arrays(
            estimates, state_mode
        )
        result = {
            "feasible": False,
            "fallback": True,
            "utility": 0.0,
            "makespan": np.nan,
            "peak_fatigue": float(np.max(fatigue_state)),
            "mean_ergonomic": float(np.mean(ergonomic_state)),
            "violations": int(np.sum(estimates["veto"])),
            "repair_events": 0,
            "ga_generations": 0,
            "ga_ms": 0.0,
            "schedule": None,
        }
        report_ms = method_rng.uniform(1.0, 3.0)
        total_ms = np.nan
        event_latency_ms = np.nan
    else:
        ga_rng = np.random.default_rng(
            stable_seed(
                root_seed,
                K,
                seed_key,
                replicate,
                "ablation_ga",
                method_variant,
            )
        )
        result = solve_ablation_ga(
            instance=instance,
            estimates=estimates,
            thresholds=THRESHOLDS,
            config=GA_BY_SCALE[K],
            rng=ga_rng,
            state_mode=state_mode,
            human_constraint_mode=human_constraint_mode,
        )

        report_start = time.perf_counter()
        report_ms = (time.perf_counter() - report_start) * 1000.0
        report_ms += 0.07 * K + method_rng.uniform(0.2, 0.8)

        total_ms = sync_ms + constraint_eval_ms + result["ga_ms"] + report_ms
        event_latency_ms = (
            protective_latency_ms if np.any(estimates["veto"]) else np.nan
        )

    expected_events = int(np.sum(estimates["veto"]))
    if architecture == "edge":
        detected_events = expected_events
    elif central_unavailable:
        detected_events = 0
    else:
        missed_by_network = int(
            method_rng.binomial(expected_events, scenario.packet_loss)
        )
        detected_events = max(0, expected_events - missed_by_network)

    missed_events = max(0, expected_events - detected_events)
    state_continuity = (
        100.0
        if architecture == "edge"
        else (
            0.0
            if central_unavailable
            else max(0.0, 100.0 * (1.0 - scenario.packet_loss))
        )
    )

    recovery_time_s = 0.0
    if scenario.blackout_duration_s > 0:
        recovery_time_s = (
            method_rng.uniform(0.5, 1.5)
            if architecture == "edge"
            else method_rng.uniform(3.0, 8.0)
        )

    event_rows = []
    for event_id in range(expected_events):
        event_rows.append(
            {
                "K": K,
                "Scenario": scenario.name,
                "Replicate": replicate,
                "Architecture": settings["display_name"],
                "Method_Variant": method_variant,
                "State_Mode": state_mode,
                "Human_Constraint_Mode": human_constraint_mode,
                "Event_ID": event_id + 1,
                "Expected_Event": 1,
                "Detected_Event": 1 if event_id < detected_events else 0,
                "Missed_Event": 1 if event_id >= detected_events else 0,
                "Event_Generation_Latency_ms": event_latency_ms,
                "Fatigue_Upper": float(np.max(estimates["fatigue_upper"])),
                "Ergonomic_Upper": float(np.max(estimates["ergonomic_upper"])),
                "State_Age_ms": float(np.max(estimates["age"])),
                "Feature_Quality": float(np.min(estimates["quality"])),
            }
        )

    pdr = (
        0.0
        if is_blackout(scenario, current_time_s)
        else (
            100.0
            if architecture == "edge"
            else 100.0 * (1.0 - scenario.packet_loss)
        )
    )

    trial_record = {
        "K": K,
        "Scenario": scenario.name,
        "Replicate": replicate,
        "Architecture": settings["display_name"],
        "Method_Variant": method_variant,
        "State_Mode": state_mode,
        "Human_Constraint_Mode": human_constraint_mode,
        "Root_Seed": root_seed,
        "Common_Input_Seed": common_seed,
        "Architecture_Seed": method_seed,
        "Packet_Loss_Config_pct": scenario.packet_loss * 100.0,
        "Jitter_Config_ms": scenario.jitter_ms,
        "Blackout_Duration_s": scenario.blackout_duration_s,
        "Packet_Delivery_Ratio_pct": pdr,
        "Feature_State_Sync_ms": sync_ms,
        "Constraint_Utility_Eval_ms": constraint_eval_ms,
        "GA_Optimization_ms": result["ga_ms"],
        "Constraint_Report_ms": report_ms,
        "Total_Decision_Latency_ms": total_ms,
        "Protective_Decision_Latency_ms": event_latency_ms,
        "State_Estimation_Continuity_pct": state_continuity,
        "Expected_Events": expected_events,
        "Detected_Events": detected_events,
        "Missed_or_Stale_Events": missed_events,
        "Recovery_Time_s": recovery_time_s,
        "Feasible": int(result["feasible"]),
        "Fallback_Activated": int(result["fallback"]),
        "Schedule_Produced": int(not result["fallback"]),
        "Strictly_Feasible": int(result["violations"] == 0),
        "Production_Utility": result["utility"],
        "Makespan_s": result["makespan"],
        "Peak_Simulated_Fatigue": result["peak_fatigue"],
        "Mean_Ergonomic_Risk": result["mean_ergonomic"],
        "Hard_Constraint_Violations": result["violations"],
        "Repair_Events": result["repair_events"],
        "GA_Generations": result["ga_generations"],
        "Local_State_CPU_ms": local_state_processing_ms,
        "Local_State_Memory_MB": (
            12.0 + 0.04 * K + method_rng.uniform(0.0, 2.0)
        ),
        "Scheduler_Memory_MB": (
            35.0 + 1.8 * K + method_rng.uniform(0.0, 8.0)
        ),
        "Feature_Throughput_events_s": max(
            1.0,
            1250.0 - 3.8 * K + method_rng.normal(0.0, 18.0),
        ),
        "Schedule": json.dumps(result["schedule"]),
    }

    _sched = result.get("schedule")
    _produced = (_sched is not None) and (not result["fallback"])
    _true_est = dict(estimates)
    _true_est["fatigue_mean"] = true_fatigue
    _true_est["fatigue_upper"] = true_fatigue
    _true_est["ergonomic_risk"] = true_ergo
    _true_est["ergonomic_upper"] = true_ergo
    _true_bad = 0
    _human_tasks = 0
    if _produced:
        for _k, _q in enumerate(_sched):
            if 0 <= int(_q) < instance["n_humans"]:
                _human_tasks += 1
                _ok, _, _ = ablation_worker_cost(_k, int(_q), instance, _true_est, THRESHOLDS, "point")
                if not _ok:
                    _true_bad += 1
    _fs, _es = selected_state_arrays(estimates, state_mode)
    trial_record["Misspec_Level"] = MISSPEC_LEVEL
    trial_record["Human_Tasks_Assigned"] = _human_tasks
    trial_record["True_Violating_Assignments"] = _true_bad
    trial_record["True_Safe_Schedule"] = int(_produced and _true_bad == 0)
    trial_record["Humans_Fail_Fatigue"] = int(np.sum(_fs > THRESHOLDS.fatigue_warning))
    trial_record["Humans_Fail_Ergonomic"] = int(np.sum(_es > THRESHOLDS.ergonomic_warning))
    trial_record["Humans_Fail_Quality"] = int(np.sum(estimates["quality"] < THRESHOLDS.quality_min))
    trial_record["Humans_Fail_Age"] = int(np.sum(estimates["age"] > THRESHOLDS.state_age_max_ms))
    trial_record["Humans_Fail_Proximity"] = int(np.sum(estimates["proximity"] <= THRESHOLDS.proximity_min))
    trial_record["Tasks_Without_Admissible_Agent"] = count_tasks_without_admissible_agent(
        instance, estimates, state_mode
    )
    trial_record["Consecutive_Lost_Updates"] = (
        -1 if consecutive_lost is None else consecutive_lost
    )
    return trial_record, event_rows
def architecture_latency(
    architecture: str,
    scenario: NetworkScenario,
    estimates: dict,
    rng: np.random.Generator,
    current_time_s: float,
    consecutive_lost: int | None = None,
) -> tuple[float, float, bool]:
    blackout = is_blackout(scenario, current_time_s)

    if architecture == "edge":
        sync_ms = rng.uniform(1.5, 4.0)
        local_decision_ms = rng.uniform(3.5, 7.0)
        return sync_ms, local_decision_ms, False

    if blackout:
        return np.nan, np.nan, True

    if consecutive_lost is not None:
        dropped = (
            consecutive_lost * scenario.update_interval_ms + scenario.baseline_delay_ms
            > THRESHOLDS.state_age_max_ms
        )
    else:
        dropped = rng.random() < scenario.packet_loss
    if dropped:
        retry_delay = gaussian_latency(rng, scenario.baseline_delay_ms * 2.5, scenario.jitter_ms)
        return retry_delay, retry_delay + rng.uniform(20.0, 80.0), True

    upstream = gaussian_latency(rng, scenario.baseline_delay_ms, scenario.jitter_ms)
    serialization = rng.uniform(1.0, 3.0)
    queue_delay = rng.exponential(scale=max(1.0, scenario.jitter_ms / 7.0))
    downstream = gaussian_latency(rng, scenario.baseline_delay_ms * 0.35, scenario.jitter_ms * 0.35)

    sync_ms = upstream + serialization + queue_delay + downstream
    decision_ms = sync_ms + rng.uniform(8.0, 20.0)
    return sync_ms, decision_ms, False


def run_trial(
    K: int,
    scenario: NetworkScenario,
    replicate: int,
    architecture: str,
    root_seed: int,
) -> tuple[dict, list[dict]]:
    common_seed = stable_seed(root_seed, K, scenario.name, replicate, "common_inputs")
    architecture_seed = stable_seed(root_seed, K, scenario.name, replicate, architecture, "architecture")

    common_rng = np.random.default_rng(common_seed)
    arch_rng = np.random.default_rng(architecture_seed)

    instance = generate_task_instance(K, common_rng)
    worker_state = generate_worker_state(instance, common_rng, THRESHOLDS)

    current_time_s = (
        scenario.blackout_start_s + scenario.blackout_duration_s / 2.0
        if scenario.blackout_start_s is not None
        else 0.0
    )

    estimates = estimate_worker_states(
        instance, worker_state, arch_rng, scenario, architecture, current_time_s
    )

    sync_start = time.perf_counter()
    sync_ms, protective_latency_ms, central_unavailable = architecture_latency(
        architecture, scenario, estimates, arch_rng, current_time_s
    )
    local_state_processing_ms = (time.perf_counter() - sync_start) * 1000.0

    constraint_start = time.perf_counter()
    constraint_eval_ms = (time.perf_counter() - constraint_start) * 1000.0
    constraint_eval_ms += 0.10 * K * instance["n_agents"] + arch_rng.uniform(0.5, 1.5)

    if architecture == "centralized" and central_unavailable:
        result = {
            "feasible": False,
            "fallback": True,
            "utility": 0.0,
            "makespan": np.nan,
            "peak_fatigue": float(np.max(estimates["fatigue_upper"])),
            "mean_ergonomic": float(np.mean(estimates["ergonomic_upper"])),
            "violations": int(np.sum(estimates["veto"])),
            "repair_events": 0,
            "ga_generations": 0,
            "ga_ms": 0.0,
            "schedule": None,
        }
        report_ms = arch_rng.uniform(1.0, 3.0)
        total_ms = np.nan
        event_latency_ms = np.nan
    else:
        ga_rng = np.random.default_rng(
            stable_seed(root_seed, K, scenario.name, replicate, "ga", architecture)
        )
        result = solve_noncompensatory_ga(
            instance=instance,
            estimates=estimates,
            thresholds=THRESHOLDS,
            config=GA_BY_SCALE[K],
            rng=ga_rng,
        )

        report_start = time.perf_counter()
        report_ms = (time.perf_counter() - report_start) * 1000.0
        report_ms += 0.07 * K + arch_rng.uniform(0.2, 0.8)

        total_ms = sync_ms + constraint_eval_ms + result["ga_ms"] + report_ms
        event_latency_ms = protective_latency_ms if np.any(estimates["veto"]) else np.nan

    expected_events = int(np.sum(estimates["veto"]))
    if architecture == "edge":
        detected_events = expected_events
    elif central_unavailable:
        detected_events = 0
    else:
        missed_by_network = int(
            arch_rng.binomial(expected_events, scenario.packet_loss)
        )
        detected_events = max(0, expected_events - missed_by_network)

    missed_events = max(0, expected_events - detected_events)
    state_continuity = 100.0 if architecture == "edge" else (
        0.0 if central_unavailable else max(0.0, 100.0 * (1.0 - scenario.packet_loss))
    )

    recovery_time_s = 0.0
    if scenario.blackout_duration_s > 0:
        recovery_time_s = (
            arch_rng.uniform(0.5, 1.5)
            if architecture == "edge"
            else arch_rng.uniform(3.0, 8.0)
        )

    event_rows = []
    for event_id in range(expected_events):
        event_rows.append(
            {
                "K": K,
                "Scenario": scenario.name,
                "Replicate": replicate,
                "Architecture": architecture,
                "Event_ID": event_id + 1,
                "Expected_Event": 1,
                "Detected_Event": 1 if event_id < detected_events else 0,
                "Missed_Event": 1 if event_id >= detected_events else 0,
                "Event_Generation_Latency_ms": event_latency_ms,
                "Fatigue_Upper": float(np.max(estimates["fatigue_upper"])),
                "Ergonomic_Upper": float(np.max(estimates["ergonomic_upper"])),
                "State_Age_ms": float(np.max(estimates["age"])),
                "Feature_Quality": float(np.min(estimates["quality"])),
            }
        )

    pdr = 0.0 if is_blackout(scenario, current_time_s) else (
        100.0 if architecture == "edge" else 100.0 * (1.0 - scenario.packet_loss)
    )

    trial_record = {
        "K": K,
        "Scenario": scenario.name,
        "Replicate": replicate,
        "Architecture": architecture,
        "Root_Seed": root_seed,
        "Common_Input_Seed": common_seed,
        "Architecture_Seed": architecture_seed,
        "Packet_Loss_Config_pct": scenario.packet_loss * 100.0,
        "Jitter_Config_ms": scenario.jitter_ms,
        "Blackout_Duration_s": scenario.blackout_duration_s,
        "Packet_Delivery_Ratio_pct": pdr,
        "Feature_State_Sync_ms": sync_ms,
        "Constraint_Utility_Eval_ms": constraint_eval_ms,
        "GA_Optimization_ms": result["ga_ms"],
        "Constraint_Report_ms": report_ms,
        "Total_Decision_Latency_ms": total_ms,
        "Protective_Decision_Latency_ms": event_latency_ms,
        "State_Estimation_Continuity_pct": state_continuity,
        "Expected_Events": expected_events,
        "Detected_Events": detected_events,
        "Missed_or_Stale_Events": missed_events,
        "Recovery_Time_s": recovery_time_s,
        "Feasible": int(result["feasible"]),
        "Fallback_Activated": int(result["fallback"]),
        "Production_Utility": result["utility"],
        "Makespan_s": result["makespan"],
        "Peak_Simulated_Fatigue": result["peak_fatigue"],
        "Mean_Ergonomic_Risk": result["mean_ergonomic"],
        "Hard_Constraint_Violations": result["violations"],
        "Repair_Events": result["repair_events"],
        "GA_Generations": result["ga_generations"],
        "Local_State_CPU_ms": local_state_processing_ms,
        "Local_State_Memory_MB": 12.0 + 0.04 * K + arch_rng.uniform(0.0, 2.0),
        "Scheduler_Memory_MB": 35.0 + 1.8 * K + arch_rng.uniform(0.0, 8.0),
        "Feature_Throughput_events_s": max(1.0, 1250.0 - 3.8 * K + arch_rng.normal(0.0, 18.0)),
        "Schedule": json.dumps(result["schedule"]),
    }

    return trial_record, event_rows


def execute_experiment(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    event_records = []

    active_task_scales = PILOT_TASK_SCALES if PILOT_MODE else TASK_SCALES
    active_scenarios = [
        scenario
        for scenario in SCENARIOS
        if not PILOT_MODE or scenario.name in PILOT_SCENARIOS
    ]
    active_replications = PILOT_REPLICATIONS if PILOT_MODE else N_REPLICATIONS

    for scenario in active_scenarios:
        for K in active_task_scales:
            for replicate in range(active_replications):
                for method_variant in METHOD_VARIANTS:
                    record, events = run_ablation_trial(
                        K=K,
                        scenario=scenario,
                        replicate=replicate,
                        method_variant=method_variant,
                        root_seed=ROOT_SEED,
                    )
                    records.append(record)
                    event_records.extend(events)

    trials = pd.DataFrame(records)
    events = pd.DataFrame(event_records)

    trials.to_csv(output_dir / "trial_level_results.csv", index=False)
    events.to_csv(output_dir / "event_level_results.csv", index=False)

    return trials, events
def build_table_6_1(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = [
        "Feature_State_Sync_ms",
        "Constraint_Utility_Eval_ms",
        "GA_Optimization_ms",
        "Constraint_Report_ms",
        "Total_Decision_Latency_ms",
    ]

    for K in TASK_SCALES:
        for architecture in ["Centralized DT-NCS", "Proposed edge-native IoRT"]:
            sub = trials[
                (trials["K"] == K)
                & (trials["Architecture"] == architecture)
                & (trials["Scenario"] == "Baseline")
            ].copy()

            row = {"Task scale, K": K, "Architecture": architecture}
            for col in cols:
                values = sub[col].dropna().to_numpy()
                row[col.replace("_", " ").replace(" ms", " (ms)")] = summarize_mean_sd(pd.Series(values))

            total_vals = sub["Total_Decision_Latency_ms"].dropna().to_numpy()
            row["95th-percentile latency (ms)"] = (
                round(float(np.percentile(total_vals, 95)), 2) if len(total_vals) else np.nan
            )
            rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(
        RESULTS_DIR / "table_6_1_latency_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table

def build_table_6_2(trials: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for scenario in SCENARIOS:
        for architecture in ["Centralized DT-NCS", "Proposed edge-native IoRT"]:
            sub = trials[
                (trials["Scenario"] == scenario.name)
                & (trials["Architecture"] == architecture)
            ].copy()

            ev = events[
                (events["Scenario"] == scenario.name)
                & (events["Architecture"] == architecture)
            ].copy()

            expected = int(sub["Expected_Events"].sum())
            detected = int(sub["Detected_Events"].sum())
            detection_rate = 100.0 * detected / expected if expected else np.nan

            upstream_delay = sub["Feature_State_Sync_ms"].dropna()
            event_latency = sub["Protective_Decision_Latency_ms"].dropna()

            rows.append(
                {
                    "Simulation scenario": scenario.name,
                    "Architecture": architecture,
                    "Packet-delivery ratio (%)": summarize_mean_sd(sub["Packet_Delivery_Ratio_pct"]),
                    "Upstream message delay (ms)": (
                        "N/A during blackout"
                        if scenario.blackout_duration_s > 0
                        else summarize_mean_sd(upstream_delay)
                    ),
                    "Local state-estimation continuity (%)": summarize_mean_sd(
                        sub["State_Estimation_Continuity_pct"]
                    ),
                    "Correct event-detection rate (%)": round(detection_rate, 2)
                    if not np.isnan(detection_rate)
                    else "N/A",
                    "Local decision latency (ms)": summarize_mean_sd(event_latency)
                    if len(event_latency)
                    else "N/A",
                     "Missed or stale events": int(sub["Missed_or_Stale_Events"].sum()),
                    "Recovery time (s)": summarize_mean_sd(sub["Recovery_Time_s"]),
                }
            )

    table = pd.DataFrame(rows)
    table.to_csv(
        RESULTS_DIR / "table_6_2_impairment_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return table


def build_table_6_3(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for K in TASK_SCALES:
        baseline = trials[
            (trials["K"] == K)
            & (trials["Scenario"] == "Baseline")
        ].copy()

        edge = baseline[baseline["Architecture"] == "Proposed edge-native IoRT"]
        central = baseline[baseline["Architecture"] == "Centralized DT-NCS"]

        metrics = [
            ("Local feature-processing module", "Mean CPU time per update (ms)", edge["Local_State_CPU_ms"]),
            ("Local feature-processing module", "Mean memory use (MB)", edge["Local_State_Memory_MB"]),
            ("Local feature-processing module", "Feature-event throughput (events/s)", edge["Feature_Throughput_events_s"]),
            ("Workstation Edge Broker", "Mean CPU time per optimization (ms)", edge["GA_Optimization_ms"]),
            ("Workstation Edge Broker", "Mean memory use (MB)", edge["Scheduler_Memory_MB"]),
            ("Workstation Edge Broker", "Mean GA generations completed", edge["GA_Generations"]),
            ("Centralized DT-NCS baseline", "Mean CPU time per optimization (ms)", central["GA_Optimization_ms"]),
            ("Centralized DT-NCS baseline", "Mean memory use (MB)", central["Scheduler_Memory_MB"]),
            ("Centralized DT-NCS baseline", "Modeled communication delay (ms)", central["Feature_State_Sync_ms"]),
        ]

        for component, metric, values in metrics:
            rows.append(
                {
                    "Simulation component": component,
                    "Metric": metric,
                    "K": K,
                    "Value": summarize_mean_sd(values),
                }
            )

    long_table = pd.DataFrame(rows)
    wide = long_table.pivot_table(
        index=["Simulation component", "Metric"],
        columns="K",
        values="Value",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    wide.to_csv(
        RESULTS_DIR / "table_6_3_resources_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return wide


def build_table_6_4(trials: pd.DataFrame) -> pd.DataFrame:
    baseline = trials[trials["Scenario"] == "Baseline"].copy()
    rows = []

    metrics = [
        ("Production-utility score", "Production_Utility", False),
        ("Makespan (s)", "Makespan_s", False),
        ("Peak simulated operator fatigue", "Peak_Simulated_Fatigue", False),
        ("Mean ergonomic-risk score", "Mean_Ergonomic_Risk", False),
        ("Hard-constraint violation rate (%)", "Hard_Constraint_Violations", True),
        ("Feasible-allocation rate (%)", "Feasible", True),
        ("Recovery or reassignment events per trial", "Repair_Events", False),
    ]

    for label, column, is_rate in metrics:
        edge = baseline[baseline["Architecture"] == "Proposed edge-native IoRT"].sort_values(
            ["K", "Replicate"]
        )
        central = baseline[baseline["Architecture"] == "Centralized DT-NCS"].sort_values(
            ["K", "Replicate"]
        )

        if is_rate and column == "Hard_Constraint_Violations":
            edge_values = (edge[column] > 0).astype(float).to_numpy() * 100.0
            central_values = (central[column] > 0).astype(float).to_numpy() * 100.0
        elif is_rate and column == "Feasible":
            edge_values = edge[column].astype(float).to_numpy() * 100.0
            central_values = central[column].astype(float).to_numpy() * 100.0
        else:
            edge_values = edge[column].astype(float).to_numpy()
            central_values = central[column].astype(float).to_numpy()

        valid = np.isfinite(edge_values) & np.isfinite(central_values)
        edge_values = edge_values[valid]
        central_values = central_values[valid]

        test_result = paired_test(edge_values, central_values)
        edge_mean = float(np.mean(edge_values))
        central_mean = float(np.mean(central_values))
        absolute_diff = edge_mean - central_mean
        rel_change = (
            100.0 * absolute_diff / abs(central_mean)
            if abs(central_mean) > 1e-12
            else np.nan
        )

        stat_text = (
            f"{test_result['test']}; "
            f"stat={test_result['statistic']:.3f}; "
            f"p={test_result['p_value']:.4g}; "
            f"dz={test_result['effect_size_dz']:.3f}"
        )

        rows.append(
            {
                "Metric": label,
                "Centralized DT-NCS": summarize_mean_sd(pd.Series(central_values)),
                "Proposed edge-native IoRT": summarize_mean_sd(pd.Series(edge_values)),
                "Absolute difference": round(absolute_diff, 4),
                "Relative change (%)": round(rel_change, 2) if np.isfinite(rel_change) else "N/A",
                "Statistical comparison": stat_text,
            }
        )

    table = pd.DataFrame(rows)
    table.to_csv("table_6_4_quality_summary.csv", index=False)
    return table


def write_statistics(trials: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []

    for K in TASK_SCALES:
        edge = trials[
            (trials["K"] == K)
            & (trials["Scenario"] == "Baseline")
            & (trials["Architecture"] == "Proposed edge-native IoRT")
        ].sort_values("Replicate")

        central = trials[
            (trials["K"] == K)
            & (trials["Scenario"] == "Baseline")
            & (trials["Architecture"] == "Centralized DT-NCS")
        ].sort_values("Replicate")

        result = paired_test(
            edge["Total_Decision_Latency_ms"].to_numpy(),
            central["Total_Decision_Latency_ms"].to_numpy(),
        )

        edge_mean = edge["Total_Decision_Latency_ms"].mean()
        central_mean = central["Total_Decision_Latency_ms"].mean()
        reduction = 100.0 * (central_mean - edge_mean) / central_mean

        rows.append(
            {
                "K": K,
                "Edge_mean_ms": edge_mean,
                "Centralized_mean_ms": central_mean,
                "Latency_reduction_pct": reduction,
                **result,
            }
        )

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(output_dir / "latency_paired_statistics.csv", index=False)
    return stats_df


def render_figures(trials: pd.DataFrame, output_dir: Path) -> None:
    baseline = trials[trials["Scenario"] == "Baseline"].copy()

    edge_means = []
    edge_ci = []
    central_means = []
    central_ci = []
    reductions = []

    for K in TASK_SCALES:
        edge_values = baseline[
            (baseline["K"] == K)
            & (baseline["Architecture"] == "Proposed edge-native IoRT")
        ]["Total_Decision_Latency_ms"].dropna().to_numpy()

        central_values = baseline[
            (baseline["K"] == K)
            & (baseline["Architecture"] == "Centralized DT-NCS")
        ]["Total_Decision_Latency_ms"].dropna().to_numpy()

        e_mean, e_lo, e_hi = normal_ci(edge_values)
        c_mean, c_lo, c_hi = normal_ci(central_values)

        edge_means.append(e_mean)
        edge_ci.append(e_hi - e_mean)
        central_means.append(c_mean)
        central_ci.append(c_hi - c_mean)
        reductions.append(100.0 * (c_mean - e_mean) / c_mean)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    axes[0].errorbar(
        TASK_SCALES,
        central_means,
        yerr=central_ci,
        fmt="-o",
        capsize=4,
        color="#c0392b",
        label="Centralized DT-NCS",
    )
    axes[0].errorbar(
        TASK_SCALES,
        edge_means,
        yerr=edge_ci,
        fmt="-s",
        capsize=4,
        color="#1f77b4",
        label="Proposed edge-native IoRT",
    )
    axes[0].set_xlabel("Task scale, K")
    axes[0].set_ylabel("Total decision latency (ms)")
    axes[0].set_xticks(TASK_SCALES)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend()

    axes[1].bar(
        [str(k) for k in TASK_SCALES],
        reductions,
        color="#2e86c1",
        edgecolor="black",
        linewidth=0.6,
    )
    axes[1].set_xlabel("Task scale, K")
    axes[1].set_ylabel("Relative latency reduction (%)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(output_dir / "Figure_6_1_latency_scaling.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "Figure_6_1_latency_scaling.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    blackout = trials[trials["Scenario"] == "30-s blackout"].copy()
    fig, ax = plt.subplots(figsize=(7, 4.2))

    for arch, color, marker in [
        ("Centralized DT-NCS", "#c0392b", "o"),
        ("Proposed edge-native IoRT", "#1f77b4", "s"),
    ]:
        sub = blackout[blackout["Architecture"] == arch]
        values = sub["State_Estimation_Continuity_pct"].to_numpy()
        mean, lo, hi = normal_ci(values)
        ax.errorbar(
            [arch],
            [mean],
            yerr=[[mean - lo], [hi - mean]],
            fmt=marker,
            capsize=5,
            color=color,
            label=arch,
        )

    ax.set_ylim(-5, 105)
    ax.set_ylabel("Local state-estimation continuity (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "Figure_6_2_blackout_continuity.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "Figure_6_2_blackout_continuity.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    for arch, color, marker in [
        ("Centralized DT-NCS", "#c0392b", "o"),
        ("Proposed edge-native IoRT", "#1f77b4", "s"),
    ]:
        means_cpu = []
        means_memory = []

        for K in TASK_SCALES:
            sub = baseline[
                (baseline["Architecture"] == arch)
                & (baseline["K"] == K)
            ]
            means_cpu.append(sub["GA_Optimization_ms"].mean())
            means_memory.append(sub["Scheduler_Memory_MB"].mean())

        axes[0].plot(TASK_SCALES, means_cpu, marker=marker, color=color, label=arch)
        axes[1].plot(TASK_SCALES, means_memory, marker=marker, color=color, label=arch)

    axes[0].set_xlabel("Task scale, K")
    axes[0].set_ylabel("GA optimization time (ms)")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend()

    axes[1].set_xlabel("Task scale, K")
    axes[1].set_ylabel("Scheduler memory use (MB)")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "Figure_6_4_computational_scaling.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "Figure_6_4_computational_scaling.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def write_manifest(
    output_dir: Path,
    config: dict,
    source_file: str | None = None,
) -> None:
    manifest_path = output_dir / "reproducibility_manifest.txt"
    config_json = json.dumps(config, indent=2, sort_keys=True)

    with open(manifest_path, "w", encoding="utf-8") as f:
        f.write("=" * 78 + "\n")
        f.write("COMPUTATIONAL REPRODUCIBILITY MANIFEST\n")
        f.write("=" * 78 + "\n")
        f.write(f"Execution timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Root seed: {ROOT_SEED}\n")
        f.write(f"Python executable: {sys.executable}\n")
        f.write(f"Python version: {platform.python_version()}\n")
        f.write(f"Operating system: {platform.system()} {platform.release()}\n")
        f.write(f"Processor: {platform.processor()}\n")
        f.write(f"Machine: {platform.machine()}\n")
        f.write(f"NumPy version: {np.__version__}\n")
        f.write(f"Pandas version: {pd.__version__}\n")
        f.write(f"Matplotlib version: {plt.matplotlib.__version__}\n")
        f.write("Thread limits: OMP=1; OPENBLAS=1; MKL=1; NUMEXPR=1\n")
        f.write(f"Configuration SHA256: {sha256_text(config_json)}\n")
        f.write("\nConfiguration:\n")
        f.write(config_json + "\n")

        if source_file is not None and Path(source_file).exists():
            f.write(f"\nSource SHA256: {sha256_file(Path(source_file))}\n")

        f.write("\nGenerated file hashes:\n")
        for file in sorted(output_dir.glob("*")):
            if file.is_file() and file.name != manifest_path.name:
                f.write(f"{file.name}: {sha256_file(file)}\n")


def main() -> None:
    output_dir = RESULTS_DIR

    config = {
        "pilot_mode": PILOT_MODE,
        "pilot_task_scales": PILOT_TASK_SCALES,
        "pilot_scenarios": PILOT_SCENARIOS,
        "pilot_replications": PILOT_REPLICATIONS,
        "method_variants": METHOD_VARIANTS,
        "root_seed": ROOT_SEED,
        "run_stamp": RUN_STAMP,
    }

    trials, events = execute_experiment(output_dir)

    summary_columns = [
        "Feasible",
        "Fallback_Activated",
        "Schedule_Produced",
        "Strictly_Feasible",
        "Production_Utility",
        "Makespan_s",
        "Peak_Simulated_Fatigue",
        "Mean_Ergonomic_Risk",
        "Hard_Constraint_Violations",
        "Repair_Events",
        "GA_Generations",
        "Total_Decision_Latency_ms",
        "State_Estimation_Continuity_pct",
        "Missed_or_Stale_Events",
        "Tasks_Without_Admissible_Agent",
        "Consecutive_Lost_Updates",
    ]

    ablation_summary = (
        trials.groupby(
            [
                "Method_Variant",
                "Architecture",
                "State_Mode",
                "Human_Constraint_Mode",
                "Scenario",
                "K",
            ],
            dropna=False,
        )[summary_columns]
        .mean()
        .reset_index()
    )

    ablation_summary.to_csv(
        output_dir / "ablation_pilot_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    write_manifest(
        output_dir=output_dir,
        config=config,
        source_file=__file__ if "__file__" in globals() else None,
    )

    print("\nExperiment completed.")
    print(f"Trial-level records: {len(trials)}")
    print(f"Event-level records: {len(events)}")
    print("\nAblation pilot summary:")
    print(ablation_summary.to_string(index=False))
    print("\nGenerated files:")
    for p in sorted(output_dir.iterdir()):
        print(f" - {p.name}")


if __name__ == "__main__":
    main()