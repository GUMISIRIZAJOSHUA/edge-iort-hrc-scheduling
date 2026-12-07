from pathlib import Path

src = Path("code/run_ablation_experiment_v2.py").read_text(encoding="utf-8")

def sub(text, old, new, start=0):
    i = text.find(old, start)
    assert i != -1, "anchor not found: " + old[:70]
    return text[:i] + new + text[i + len(old):]

src = sub(src,
 'THRESHOLD_SCALE = float(os.environ.get("THRESHOLD_SCALE", "1.0"))\nRUN_STAMP',
 'THRESHOLD_SCALE = float(os.environ.get("THRESHOLD_SCALE", "1.0"))\n'
 'MISSPEC_LEVEL = os.environ.get("MISSPEC_LEVEL", "none").lower()\n'
 'MISSPEC_PARAMS = {\n'
 '    "none": {"bias": 0.0, "hetero": 0.0, "ergo_offset": 0.0},\n'
 '    "mild": {"bias": 0.04, "hetero": 0.15, "ergo_offset": 0.10},\n'
 '    "severe": {"bias": 0.10, "hetero": 0.30, "ergo_offset": 0.35},\n'
 '}\n'
 'if MISSPEC_LEVEL not in MISSPEC_PARAMS:\n'
 '    raise ValueError("MISSPEC_LEVEL must be none, mild or severe")\n'
 'RUN_STAMP')

src = sub(src,
 '    f"_scale{THRESHOLD_SCALE:g}"\n)',
 '    f"_scale{THRESHOLD_SCALE:g}"\n'
 '    + (f"_misspec_{MISSPEC_LEVEL}" if MISSPEC_LEVEL != "none" else "")\n)')

src = sub(src,
 '    "threshold_scale": THRESHOLD_SCALE,\n}',
 '    "threshold_scale": THRESHOLD_SCALE,\n    "misspec_level": MISSPEC_LEVEL,\n}')

src = sub(src,
 'observation = np.clip(base_latent + local_noise, 0.0, 1.0)',
 'observation = np.clip(base_latent + local_noise - worker_state.get("sensor_bias", 0.0), 0.0, 1.0)')

start = src.index("def run_ablation_trial(")

src = sub(src,
 '    worker_state = generate_worker_state(instance, common_rng, THRESHOLDS)\n',
 '    worker_state = generate_worker_state(instance, common_rng, THRESHOLDS)\n'
 '    _mp = MISSPEC_PARAMS[MISSPEC_LEVEL]\n'
 '    _mrng = np.random.default_rng(stable_seed(root_seed, K, seed_key, replicate, "misspec"))\n'
 '    _nh = instance["n_humans"]\n'
 '    _hetero = _mrng.normal(0.0, _mp["hetero"], size=_nh)\n'
 '    _eoff = _mp["ergo_offset"] * _mrng.uniform(0.5, 1.5, size=_nh)\n'
 '    true_fatigue = np.clip(worker_state["latent_fatigue"] * (1.0 + _hetero), 0.0, 1.0)\n'
 '    true_ergo = np.clip(1.0 + 3.0 * float(np.mean(instance["task_demand"])) + 1.8 * true_fatigue + _eoff, 0.0, 5.0)\n'
 '    if MISSPEC_LEVEL != "none":\n'
 '        worker_state["latent_fatigue"] = true_fatigue.copy()\n'
 '        worker_state["sensor_bias"] = _mp["bias"]\n',
 start)

src = sub(src,
 '    trial_record["Tasks_Without_Admissible_Agent"] = count_tasks_without_admissible_agent(',
 '    _sched = result.get("schedule")\n'
 '    _produced = (_sched is not None) and (not result["fallback"])\n'
 '    _true_est = dict(estimates)\n'
 '    _true_est["fatigue_mean"] = true_fatigue\n'
 '    _true_est["fatigue_upper"] = true_fatigue\n'
 '    _true_est["ergonomic_risk"] = true_ergo\n'
 '    _true_est["ergonomic_upper"] = true_ergo\n'
 '    _true_bad = 0\n'
 '    _human_tasks = 0\n'
 '    if _produced:\n'
 '        for _k, _q in enumerate(_sched):\n'
 '            if 0 <= int(_q) < instance["n_humans"]:\n'
 '                _human_tasks += 1\n'
 '                _ok, _, _ = ablation_worker_cost(_k, int(_q), instance, _true_est, THRESHOLDS, "point")\n'
 '                if not _ok:\n'
 '                    _true_bad += 1\n'
 '    _fs, _es = selected_state_arrays(estimates, state_mode)\n'
 '    trial_record["Misspec_Level"] = MISSPEC_LEVEL\n'
 '    trial_record["Human_Tasks_Assigned"] = _human_tasks\n'
 '    trial_record["True_Violating_Assignments"] = _true_bad\n'
 '    trial_record["True_Safe_Schedule"] = int(_produced and _true_bad == 0)\n'
 '    trial_record["Humans_Fail_Fatigue"] = int(np.sum(_fs > THRESHOLDS.fatigue_warning))\n'
 '    trial_record["Humans_Fail_Ergonomic"] = int(np.sum(_es > THRESHOLDS.ergonomic_warning))\n'
 '    trial_record["Humans_Fail_Quality"] = int(np.sum(estimates["quality"] < THRESHOLDS.quality_min))\n'
 '    trial_record["Humans_Fail_Age"] = int(np.sum(estimates["age"] > THRESHOLDS.state_age_max_ms))\n'
 '    trial_record["Humans_Fail_Proximity"] = int(np.sum(estimates["proximity"] <= THRESHOLDS.proximity_min))\n'
 '    trial_record["Tasks_Without_Admissible_Agent"] = count_tasks_without_admissible_agent(',
 start)

Path("code/run_ablation_experiment_v3.py").write_text(src, encoding="utf-8")
print("Wrote code/run_ablation_experiment_v3.py")