"""
Adversarial V2X / SPaT spoofing threat models targeting cooperative AVs
at signalized intersections under visual occlusion.
"""
import random
from typing import List, Optional, Tuple
from .signal_sim import PHASE_DURATIONS, StepObservation


class SpatAttack:
    """Base interface for V2X SPaT spoofing models."""

    name: str = "benign"

    def reset(self) -> None:
        pass

    def apply(self, obs: StepObservation, rng: random.Random) -> StepObservation:
        return obs


class BenignChannel(SpatAttack):
    name = "benign"


class FalseGreenOcclusionAttack(SpatAttack):
    """
    Safety-critical attack: attacker waits for visual occlusion during a RED
    phase and injects a falsified GREEN SPaT message to induce a red-light run.
    """

    name = "false_green_occlusion"

    def __init__(self, fake_green_start_s: float = 14.0):
        self.fake_green_start_s = fake_green_start_s
        self._attack_t0: Optional[float] = None

    def reset(self) -> None:
        self._attack_t0 = None

    def apply(self, obs: StepObservation, rng: random.Random) -> StepObservation:
        if obs.occluded and obs.true_phase == "RED" and obs.spat_received:
            if self._attack_t0 is None:
                self._attack_t0 = obs.t
            elapsed = obs.t - self._attack_t0
            obs.spat_phase = "GREEN"
            obs.spat_remaining_s = max(1.0, self.fake_green_start_s - elapsed + rng.gauss(0.0, 0.15))
            obs.attack_active = True
        return obs


class CountdownDriftAttack(SpatAttack):
    """
    Stealthy phase-timing manipulation: attacker gradually inflates reported
    remaining time (+drift_rate s/s) during occlusion so single-step jumps
    appear small while biasing the vehicle's stop/go decision.
    """

    name = "countdown_drift"

    def __init__(self, drift_rate_sps: float = 0.55):
        self.drift_rate_sps = drift_rate_sps
        self._attack_t0: Optional[float] = None

    def reset(self) -> None:
        self._attack_t0 = None

    def apply(self, obs: StepObservation, rng: random.Random) -> StepObservation:
        if obs.occluded and obs.spat_received and obs.spat_remaining_s is not None:
            if self._attack_t0 is None:
                self._attack_t0 = obs.t
            elapsed = obs.t - self._attack_t0
            bias = self.drift_rate_sps * elapsed
            # If true signal turns RED during drift, keep spoofing GREEN
            if obs.true_phase in ("YELLOW", "RED") and elapsed > 1.0:
                obs.spat_phase = "GREEN"
                obs.spat_remaining_s = max(2.0, 8.0 + 0.25 * elapsed + rng.gauss(0.0, 0.15))
            else:
                obs.spat_remaining_s = min(
                    PHASE_DURATIONS[obs.spat_phase],
                    obs.spat_remaining_s + bias,
                )
            obs.attack_active = True
        return obs


class ReplaySpatAttack(SpatAttack):
    """
    Replay attack: attacker records benign GREEN SPaT packets earlier in the
    approach and replays them once the AV enters occlusion on RED.
    """

    name = "replay_attack"

    def __init__(self):
        self._buffer: List[Tuple[str, float]] = []
        self._idx: int = 0

    def reset(self) -> None:
        self._buffer = []
        self._idx = 0

    def apply(self, obs: StepObservation, rng: random.Random) -> StepObservation:
        if (not obs.occluded) and obs.spat_received and obs.spat_phase == "GREEN" and obs.spat_remaining_s is not None:
            self._buffer.append((obs.spat_phase, obs.spat_remaining_s))
            return obs

        if obs.occluded and obs.true_phase == "RED" and obs.spat_received:
            if self._buffer:
                p, rem = self._buffer[self._idx % len(self._buffer)]
                self._idx += 1
            else:
                p, rem = "GREEN", max(2.0, 16.0 - 0.2 * self._idx)
                self._idx += 1
            obs.spat_phase = p
            obs.spat_remaining_s = rem
            obs.attack_active = True
        return obs


class IntermittentStealthyAttack(SpatAttack):
    """
    Intermittent spoofing: injects falsified GREEN SPaT packets on only
    spoof_prob (default 45%) of V2X frames during occlusion to evade naive
    consecutive-packet anomaly checks.
    """

    name = "intermittent_stealthy"

    def __init__(self, spoof_prob: float = 0.45):
        self.spoof_prob = spoof_prob
        self._attack_t0: Optional[float] = None

    def reset(self) -> None:
        self._attack_t0 = None

    def apply(self, obs: StepObservation, rng: random.Random) -> StepObservation:
        if obs.occluded and obs.true_phase == "RED" and obs.spat_received:
            if self._attack_t0 is None:
                self._attack_t0 = obs.t
            if rng.random() < self.spoof_prob:
                elapsed = obs.t - self._attack_t0
                obs.spat_phase = "GREEN"
                obs.spat_remaining_s = max(2.0, 11.0 - 0.5 * elapsed + rng.gauss(0.0, 0.2))
                obs.attack_active = True
        return obs


def build_attacks() -> List[SpatAttack]:
    return [
        BenignChannel(),
        FalseGreenOcclusionAttack(),
        CountdownDriftAttack(),
        ReplaySpatAttack(),
        IntermittentStealthyAttack(),
    ]
