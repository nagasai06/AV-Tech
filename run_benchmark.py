#!/usr/bin/env python3
"""
Reproducible Monte Carlo benchmark evaluating physics-informed Bayesian-Kalman
NIS/CUSUM spoofing detection for cooperative AVs under visual occlusion.

Usage:
    python3 run_benchmark.py
"""
import csv
import os
import random
from typing import Dict, List, Tuple

from src.attacks import (
    BenignChannel,
    CountdownDriftAttack,
    FalseGreenOcclusionAttack,
    IntermittentStealthyAttack,
    ReplaySpatAttack,
    SpatAttack,
    build_attacks,
)
from src.estimator import ResilientBayesianKalmanDetector, UnprotectedBaselineEstimator
from src.plotting import plot_attack_trajectory, plot_benchmark_bars, plot_occlusion_sensitivity
from src.signal_sim import EgoVehicle, IntersectionSignal, SimConfig, sample_observation


def run_episode(
    attack: SpatAttack,
    cfg: SimConfig,
    seed: int,
    record_trace: bool = False,
) -> Tuple[Dict, Dict]:
    rng = random.Random(seed)
    attack.reset()

    # Initialize signal so vehicle approaches stopbar during RED occlusion
    # (or GREEN->YELLOW->RED for countdown drift / replay)
    if attack.name in ("countdown_drift",):
        init_phase = "GREEN"
        init_rem = rng.uniform(9.5, 13.0)
    elif attack.name == "replay_attack":
        init_phase = "GREEN"
        init_rem = rng.uniform(5.5, 7.5)
    else:
        init_phase = "RED"
        init_rem = rng.uniform(20.0, 25.0)

    sig = IntersectionSignal(init_phase=init_phase, init_remaining_s=init_rem)
    ego_base = EgoVehicle(cfg.init_distance_m + rng.uniform(-12.0, 12.0), cfg.init_speed_mps + rng.uniform(-1.0, 1.0), cfg)
    ego_res = EgoVehicle(ego_base.distance_m, ego_base.speed_mps, cfg)

    est_base = UnprotectedBaselineEstimator(dt=cfg.dt)
    est_res = ResilientBayesianKalmanDetector(dt=cfg.dt)

    n_steps = int(cfg.horizon_s / cfg.dt)
    first_attack_t = None
    first_alarm_t = None
    phase_correct_base = 0
    phase_correct_res = 0
    occluded_steps = 0

    trace = {"t": [], "true_rem": [], "spat_rem": [], "est_rem": [], "cusum": [], "alarm": []}

    for step in range(n_steps):
        t = step * cfg.dt
        true_phase, true_rem = sig.step(cfg.dt)
        obs = sample_observation(t, true_phase, true_rem, cfg, rng)
        obs = attack.apply(obs, rng)

        if obs.attack_active and first_attack_t is None:
            first_attack_t = t

        out_base = est_base.update(obs, ego_base.distance_m, ego_base.speed_mps)
        out_res = est_res.update(obs, ego_res.distance_m, ego_res.speed_mps)

        if out_res.alarm and first_alarm_t is None:
            first_alarm_t = t

        ego_base.step(out_base.command_stop, true_phase)
        ego_res.step(out_res.command_stop, true_phase)

        if obs.occluded:
            occluded_steps += 1
            if out_base.est_phase == true_phase:
                phase_correct_base += 1
            if out_res.est_phase == true_phase:
                phase_correct_res += 1

        if record_trace:
            trace["t"].append(t)
            trace["true_rem"].append(true_rem)
            trace["spat_rem"].append(obs.spat_remaining_s if obs.spat_remaining_s is not None else true_rem)
            trace["est_rem"].append(out_res.est_remaining_s)
            trace["cusum"].append(out_res.cusum_stat)
            trace["alarm"].append(1 if out_res.alarm else 0)

    detected = (first_alarm_t is not None) and (
        first_attack_t is None or first_alarm_t >= first_attack_t - 1e-6
    )
    mttd = (first_alarm_t - first_attack_t) if (first_attack_t is not None and first_alarm_t is not None and first_alarm_t >= first_attack_t) else None

    metrics = {
        "attack_occurred": first_attack_t is not None,
        "alarm_triggered": first_alarm_t is not None,
        "detected": detected,
        "mttd_s": mttd,
        "base_rlv": ego_base.red_light_violation,
        "res_rlv": ego_res.red_light_violation,
        "base_occ_acc": phase_correct_base / max(occluded_steps, 1),
        "res_occ_acc": phase_correct_res / max(occluded_steps, 1),
    }
    return metrics, trace


def main() -> None:
    os.makedirs("results", exist_ok=True)
    cfg = SimConfig()
    n_trials = 200
    summary_rows: List[Dict] = []

    print(f"Running V2X/SPaT Spoofing Resilience Benchmark ({n_trials} Monte Carlo trials per scenario)...\n")
    header = (
        f"{'Scenario':24s} | {'Det/FPR':>8s} | {'MTTD (s)':>8s} | "
        f"{'Base RLV%':>9s} | {'Prop RLV%':>9s} | {'Base Acc%':>9s} | {'Prop Acc%':>9s}"
    )
    print(header)
    print("-" * len(header))

    for a_idx, attack in enumerate(build_attacks()):
        det_count = 0
        alarm_count = 0
        attack_trials = 0
        mttds = []
        base_rlvs = 0
        res_rlvs = 0
        base_accs = []
        res_accs = []

        for trial in range(n_trials):
            m, _ = run_episode(attack, cfg, seed=10000 * a_idx + trial)
            if m["alarm_triggered"]:
                alarm_count += 1
            if m["attack_occurred"]:
                attack_trials += 1
                if m["detected"]:
                    det_count += 1
                if m["mttd_s"] is not None:
                    mttds.append(m["mttd_s"])
            if m["base_rlv"]:
                base_rlvs += 1
            if m["res_rlv"]:
                res_rlvs += 1
            base_accs.append(m["base_occ_acc"])
            res_accs.append(m["res_occ_acc"])

        if attack.name == "benign":
            rate_pct = 100.0 * alarm_count / n_trials  # False Positive Rate
            mean_mttd = 0.0
        else:
            rate_pct = 100.0 * det_count / max(attack_trials, 1)  # True Positive Rate
            mean_mttd = sum(mttds) / len(mttds) if mttds else float("nan")

        row = {
            "attack": attack.name,
            "trials": n_trials,
            "tpr_pct": round(rate_pct, 2) if attack.name != "benign" else 0.0,
            "fpr_pct": round(rate_pct, 2) if attack.name == "benign" else 0.0,
            "mttd_s": round(mean_mttd, 3),
            "base_rlv_pct": round(100.0 * base_rlvs / n_trials, 2),
            "res_rlv_pct": round(100.0 * res_rlvs / n_trials, 2),
            "base_occ_acc_pct": round(100.0 * sum(base_accs) / n_trials, 2),
            "res_occ_acc_pct": round(100.0 * sum(res_accs) / n_trials, 2),
        }
        summary_rows.append(row)

        rate_str = f"{rate_pct:6.1f}%"
        mttd_str = "   N/A  " if attack.name == "benign" else f"{mean_mttd:7.2f}s"
        print(
            f"{attack.name:24s} | {rate_str:>8s} | {mttd_str:>8s} | "
            f"{row['base_rlv_pct']:8.1f}% | {row['res_rlv_pct']:8.1f}% | "
            f"{row['base_occ_acc_pct']:8.1f}% | {row['res_occ_acc_pct']:8.1f}%"
        )

    # Save CSV
    csv_path = os.path.join("results", "benchmark_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Figure 1: Representative False-Green Attack Trajectory
    _, trace = run_episode(FalseGreenOcclusionAttack(), cfg, seed=42, record_trace=True)
    plot_attack_trajectory(
        trace,
        occ_start=cfg.occlusion_start_s,
        occ_end=cfg.occlusion_start_s + cfg.occlusion_duration_s,
        cusum_thresh=6.0,
        out_path=os.path.join("results", "fig1_attack_trajectory.svg"),
    )

    # Figure 2: Benchmark Bar Comparison
    plot_benchmark_bars(summary_rows, out_path=os.path.join("results", "fig2_detection_benchmark.svg"))

    # Figure 3: Sensitivity Sweep over Visual Occlusion Duration (4s to 14s)
    sweep_rows = []
    for dur in (4.0, 6.0, 8.0, 10.0, 12.0, 14.0):
        scfg = SimConfig(occlusion_duration_s=dur)
        atk = FalseGreenOcclusionAttack()
        b_rlv = r_rlv = det = atk_n = 0
        n_s = 150
        for trial in range(n_s):
            m, _ = run_episode(atk, scfg, seed=50000 + int(dur * 100) + trial)
            if m["base_rlv"]:
                b_rlv += 1
            if m["res_rlv"]:
                r_rlv += 1
            if m["attack_occurred"]:
                atk_n += 1
                if m["detected"]:
                    det += 1
        sweep_rows.append((dur, 100.0 * b_rlv / n_s, 100.0 * r_rlv / n_s, 100.0 * det / max(atk_n, 1)))

    plot_occlusion_sensitivity(sweep_rows, out_path=os.path.join("results", "fig3_occlusion_sensitivity.svg"))
    print(f"\nSaved results to {csv_path} and 3 SVG figures in results/.")


if __name__ == "__main__":
    main()
