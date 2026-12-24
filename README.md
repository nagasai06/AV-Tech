# AV-Tech: V2X/SPaT Spoofing Resilience Under Visual Occlusion

**Physics-Informed Coupled Bayesian-Kalman State Estimation & Sequential CUSUM Anomaly Detection for Cooperative Autonomous Vehicles**

[![CI Benchmark & Tests](https://github.com/nagasai06/AV-Tech/actions/workflows/ci.yml/badge.svg)](https://github.com/nagasai06/AV-Tech/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Author:** Venkata Naga Sai Gudlavalleti ([venkata.gudlavalleti@gmail.com](mailto:venkata.gudlavalleti@gmail.com))  
> **Background:** M.S. Cybersecurity & Information Assurance (Univ. of Central Missouri, GPA 3.9/4.0) · B.Tech. Mechanical Engineering (Springer Nature *ESPR* 2023) · Former UCM Graduate Research Assistant (Occlusion-Aware V2X/SPaT Traffic Signal State Estimation in CARLA/SUMO)

---

## Factual Scope & Research Motivation

> **Transparency Note:** This repository is an independent, **100% synthetic discrete-time simulation benchmark** inspired by SAE J2735 V2X Signal Phase and Timing (SPaT) broadcasts (5 Hz). It extends the occlusion-aware V2X/SPaT estimation problem studied during my Graduate Research Assistantship at the University of Central Missouri to evaluate **adversarial V2X spoofing attacks**. All signal timings, vehicle kinematics, sensor noise models, and attack traces are generated synthetically in Python using zero external or proprietary datasets.

Cooperative Autonomous Vehicles (CAVs) use Infrastructure-to-Vehicle (I2V / V2X) **SPaT** broadcasts to maintain awareness of signalized intersections when forward perception is blocked by heavy vehicles or urban geometry (**visual occlusion**). However, trusting external V2X messages unconditionally during visual occlusion creates a high-severity **cyber-physical attack surface**: an adversary who spoofs, delays, or replays SPaT packets while the vehicle's camera is occluded can induce a red-light violation.

---

## System Architecture

```mermaid
flowchart LR
    A["Fixed-Time Signal Controller<br/>(G:30s / Y:4s / R:26s, 5 Hz)"] --> B["Occlusion & Channel Model<br/>(Camera Occlusion + SPaT Noise/Drop)"]
    B --> C["Adversarial SPaT Injector<br/>(False-Green / Drift / Replay / Intermittent)"]
    C --> D["Coupled Bayesian-Kalman Predictor<br/>(Phase Belief P(p_t) + Remaining Time r_t)"]
    D --> E["Dual Consistency Gate<br/>(NIS Chi-Square + Phase Surprise + CUSUM)"]
    E -->|Consistent| F["Selective Kalman & Bayesian Update"]
    E -->|Spoofing Detected| G["Reject V2X SPaT + Dead-Reckon<br/>Conservative Safe-Stop Fail-Safe"]
    F --> H["1D Ego AV Stopbar Kinematics"]
    G --> H
```

---

## Threat Models Evaluated

All four attack models are implemented cleanly in [`src/attacks.py`](src/attacks.py):

| Attack Scenario | Adversarial Mechanism | Safety Impact on Unprotected Baseline |
| :--- | :--- | :--- |
| **`false_green_occlusion`** | Waits for visual occlusion during `RED` and injects falsified `GREEN` SPaT packets. | Immediate red-light violation (**100.0%** RLV in 200 trials). |
| **`countdown_drift`** | Stealthily inflates reported remaining time (`+0.55 s/s`) during occlusion so single-step jumps stay small. | Biases stop/go decision late into `RED` (**27.0%** RLV). |
| **`replay_attack`** | Buffers legitimate `GREEN` SPaT packets observed earlier and replays them during `RED` occlusion. | Violates phase continuity with syntactically valid packets (**60.0%** RLV). |
| **`intermittent_stealthy`** | Injects spoofed `GREEN` SPaT frames on only 45% of V2X packets during occlusion. | Evades naive single-frame or short-window majority filters (**48.0%** RLV). |

---

## Defense Formulation (`src/estimator.py`)

`ResilientBayesianKalmanDetector` protects the cooperative state estimator through four coupled stages:

1. **Physics-Informed Prediction:**
   - Tracks continuous remaining phase time $\hat{r}_t$ via a 1D Kalman filter ($\hat{r}_{t|t-1} = \hat{r}_{t-1|t-1} - \Delta t$, $P_{t|t-1} = P_{t-1|t-1} + Q$) coupled with a discrete Bayesian phase belief $P(p_t \mid \mathcal{H}_{t-1})$ using a Gaussian tail transition probability near $\hat{r}_{t|t-1} \to 0$.
   - Synchronizes phase wrap-around across benign camera/SPaT boundary jitter ($\sigma = 0.22\text{ s}$) to suppress false alarms at normal phase transitions.
2. **Dual Statistical Consistency Metrics:**
   - **Normalized Innovation Squared (NIS):** $\gamma_t = \nu_t^2 / S_t \sim \chi^2_1$, where $\nu_t = z^{\text{spat}}_t - \hat{r}_{t|t-1}$ and $S_t = P_{t|t-1} + R_{\text{spat}}$.
   - **Bayesian Phase-Consistency Surprise:** $-\log P(p^{\text{spat}}_t \mid \mathcal{H}_{t-1})$, heavily penalizing physically impossible mid-phase jumps (e.g., `RED` with 15 s left suddenly jumping to `GREEN`).
3. **Two-Sided Drift & Energy CUSUM:**
   - Accumulates signed standardized innovations ($\nu_t / \sqrt{S_t}$) to detect gradual `countdown_drift` alongside a combined NIS + surprise energy CUSUM for abrupt or intermittent spoofing.
4. **Conservative Fail-Safe Fallback:**
   - Once `CUSUM > h` ($h = 6.0$), incoming V2X SPaT packets are rejected; the AV propagates its internal physics model with growing uncertainty and commands a smooth safe stop whenever $P(\text{GREEN}) < 0.92$ during occlusion.

---

## Verified Benchmark Results (200 Monte Carlo Trials / Scenario)

Exact outputs generated by `python3 run_benchmark.py` and stored in [`results/benchmark_summary.csv`](results/benchmark_summary.csv):

| Scenario | Detection Rate (TPR) / Benign FPR | Mean Time-to-Detect (MTTD) | Unprotected Red-Light Violation | **Proposed Red-Light Violation** | Unprotected Occluded Phase Acc. | **Proposed Occluded Phase Acc.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`benign`** *(clean channel)* | **0.5%** *(FPR)* | N/A | 0.0% | **0.0%** | 100.0% | **100.0%** |
| **`false_green_occlusion`** | **100.0%** | **0.00 s** | 100.0% | **0.0%** | 0.1% | **100.0%** |
| **`countdown_drift`** *(stealthy)* | **97.0%** | **3.10 s** | 27.0% | **12.5%** | 31.5% | **60.3%** |
| **`replay_attack`** | **96.5%** | **0.02 s** | 60.0% | **6.5%** | 23.9% | **92.8%** |
| **`intermittent_stealthy`** *(45%)* | **100.0%** | **0.00 s** | 48.0% | **0.0%** | 55.4% | **100.0%** |

---

## Visual Results

### 1. False-Green SPaT Spoofing Trace Under Visual Occlusion
![Attack Trajectory](results/fig1_attack_trajectory.svg)

### 2. Safety & Detection Comparison Across All Four Attack Scenarios
![Benchmark Comparison](results/fig2_detection_benchmark.svg)

### 3. Sensitivity to Visual Occlusion Duration (4 s – 14 s)
![Occlusion Sensitivity](results/fig3_occlusion_sensitivity.svg)

---

## Limitations & Open Research Questions

Being candid about where this simplified benchmark breaks down defines the exact next research problems:
1. **Stealthy Slow Timing Drift:** Under `+0.55 s/s` countdown drift, the two-sided CUSUM requires ~3.10 s to exceed threshold $h = 6.0$, leaving a residual **12.5%** red-light violation rate. Lowering detection delay without raising benign FPR requires cross-vehicle V2V corroboration or adaptive multi-hypothesis testing.
2. **Fixed-Time vs. Actuated Traffic Signals:** This benchmark assumes a known fixed-time cycle (`30s / 4s / 26s`). Real actuated or adaptive signal controllers exhibit stochastic phase extensions, widening process uncertainty $Q$ and making physics-only residual gating harder.
3. **Co-Simulation & Control Integration:** Future work will port this detector into full **CARLA + SUMO** multi-agent co-simulation with C-V2X packet delay models and Control Barrier Function (CBF) safety filters.

---

## Quick Start (Zero External Dependencies)

Requires only **Python 3.9+ standard library** (`pip install` is not required):

```bash
git clone https://github.com/nagasai06/AV-Tech.git
cd AV-Tech

# Run full 200-trial Monte Carlo benchmark and regenerate CSV + SVG plots
python3 run_benchmark.py

# Run unit tests (verifies benign FPR, TPR, MTTD, and fail-safe stopping)
python3 -m unittest discover -s tests -v
```

---

## Repository Structure

```text
AV-Tech/
├── .github/workflows/ci.yml   # Automated CI testing & benchmark verification
├── run_benchmark.py           # Reproducible Monte Carlo benchmark & sensitivity sweep
├── src/
│   ├── signal_sim.py          # Fixed-time signal controller, occlusion & 1D AV kinematics
│   ├── attacks.py             # 4 formal adversarial V2X/SPaT spoofing threat models
│   ├── estimator.py           # Coupled Bayesian-Kalman + NIS/CUSUM + Safe-Stop Fail-Safe
│   └── plotting.py            # Zero-dependency publication-grade SVG chart generator
├── tests/
│   └── test_pipeline.py       # Unit tests for false-alarm rate, detection & safety
├── results/
│   ├── benchmark_summary.csv
│   ├── fig1_attack_trajectory.svg
│   ├── fig2_detection_benchmark.svg
│   └── fig3_occlusion_sensitivity.svg
└── LICENSE                    # MIT License
```
