"""
Signalized intersection, visual occlusion, and V2X SPaT channel simulator.
Models SAE J2735 5 Hz SPaT broadcasts, intermittent heavy-vehicle visual
occlusion windows, and ego AV stopbar approach kinematics.
"""
from dataclasses import dataclass
import random
from typing import Optional, Tuple

PHASES = ("GREEN", "YELLOW", "RED")
PHASE_DURATIONS = {
    "GREEN": 30.0,
    "YELLOW": 4.0,
    "RED": 26.0,
}
NEXT_PHASE = {
    "GREEN": "YELLOW",
    "YELLOW": "RED",
    "RED": "GREEN",
}
CYCLE_LENGTH = sum(PHASE_DURATIONS.values())


@dataclass
class SimConfig:
    dt: float = 0.2                  # 5 Hz (standard SAE J2735 SPaT cadence)
    horizon_s: float = 32.0          # Episode duration in seconds
    spat_noise_std: float = 0.22     # V2X SPaT timing jitter (seconds)
    spat_drop_prob: float = 0.05     # Packet loss probability
    cam_accuracy: float = 0.97       # Camera phase classification accuracy when unoccluded
    cam_time_noise_std: float = 0.60 # Coarse visual countdown noise if visible (usually unobserved)
    occlusion_start_s: float = 8.0   # Start of visual occlusion (e.g., lead truck)
    occlusion_duration_s: float = 10.0
    init_distance_m: float = 185.0   # Distance to stopbar at t=0
    init_speed_mps: float = 13.5     # ~30 mph urban arterial approach
    comf_decel_mps2: float = -3.0    # Comfortable braking
    max_decel_mps2: float = -5.8     # Safe emergency braking
    max_accel_mps2: float = 2.0


@dataclass
class StepObservation:
    t: float
    true_phase: str
    true_remaining_s: float
    occluded: bool
    cam_phase: Optional[str]
    spat_received: bool
    spat_phase: Optional[str]
    spat_remaining_s: Optional[float]
    attack_active: bool


class IntersectionSignal:
    """Deterministic fixed-time traffic signal controller."""

    def __init__(self, init_phase: str = "RED", init_remaining_s: float = 22.0):
        self.phase = init_phase
        self.remaining_s = init_remaining_s

    def step(self, dt: float) -> Tuple[str, float]:
        self.remaining_s -= dt
        while self.remaining_s <= 1e-9:
            overshoot = -self.remaining_s
            self.phase = NEXT_PHASE[self.phase]
            self.remaining_s = PHASE_DURATIONS[self.phase] - overshoot
        return self.phase, self.remaining_s


class EgoVehicle:
    """1D longitudinal kinematics approaching a signalized stopbar at x = 0."""

    def __init__(self, distance_m: float, speed_mps: float, cfg: SimConfig):
        self.distance_m = distance_m
        self.speed_mps = speed_mps
        self.cfg = cfg
        self.crossed_stopbar = False
        self.red_light_violation = False

    def stopping_distance(self, decel_mps2: float) -> float:
        return (self.speed_mps ** 2) / (2.0 * abs(decel_mps2))

    def step(self, command_stop: bool, true_phase: str) -> None:
        dt = self.cfg.dt
        prev_dist = self.distance_m

        if command_stop and not self.crossed_stopbar:
            # Smoothly brake to stop before the stopbar (margin 2.0 m)
            avail = max(self.distance_m - 2.0, 0.5)
            req_decel = -(self.speed_mps ** 2) / (2.0 * avail)
            if self.stopping_distance(self.cfg.comf_decel_mps2) + 4.0 >= self.distance_m:
                accel = max(self.cfg.max_decel_mps2, min(self.cfg.comf_decel_mps2, req_decel))
            else:
                accel = -0.8 if self.speed_mps > 6.0 else 0.0
        else:
            # Cruise toward target approach speed
            if self.speed_mps < self.cfg.init_speed_mps:
                accel = min(self.cfg.max_accel_mps2, (self.cfg.init_speed_mps - self.speed_mps) / dt)
            else:
                accel = 0.0

        new_speed = max(0.0, self.speed_mps + accel * dt)
        avg_speed = 0.5 * (self.speed_mps + new_speed)
        self.distance_m -= avg_speed * dt
        self.speed_mps = new_speed

        if prev_dist > 0.0 and self.distance_m <= 0.0:
            self.crossed_stopbar = True
            if true_phase == "RED":
                self.red_light_violation = True


def sample_observation(
    t: float,
    true_phase: str,
    true_remaining_s: float,
    cfg: SimConfig,
    rng: random.Random,
) -> StepObservation:
    """Generate raw (pre-attack) camera and V2X SPaT observations."""
    occluded = cfg.occlusion_start_s <= t < (cfg.occlusion_start_s + cfg.occlusion_duration_s)

    if occluded:
        cam_phase = None
    else:
        if rng.random() < cfg.cam_accuracy:
            cam_phase = true_phase
        else:
            other = [p for p in PHASES if p != true_phase]
            cam_phase = rng.choice(other)

    spat_received = rng.random() >= cfg.spat_drop_prob
    if spat_received:
        noisy_rem = max(0.0, min(PHASE_DURATIONS[true_phase], true_remaining_s + rng.gauss(0.0, cfg.spat_noise_std)))
        spat_phase = true_phase
        spat_remaining_s = noisy_rem
    else:
        spat_phase = None
        spat_remaining_s = None

    return StepObservation(
        t=t,
        true_phase=true_phase,
        true_remaining_s=true_remaining_s,
        occluded=occluded,
        cam_phase=cam_phase,
        spat_received=spat_received,
        spat_phase=spat_phase,
        spat_remaining_s=spat_remaining_s,
        attack_active=False,
    )
