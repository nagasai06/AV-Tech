"""
Coupled Bayesian Phase + Kalman Remaining-Time Estimator with NIS Chi-Square
and Two-Sided CUSUM Spoofing Detection + Conservative Fail-Safe Control.
"""
from dataclasses import dataclass
import math
from typing import Dict, Tuple
from .signal_sim import NEXT_PHASE, PHASE_DURATIONS, PHASES, StepObservation


@dataclass
class EstimatorOutput:
    est_phase: str
    est_remaining_s: float
    phase_probs: Dict[str, float]
    nis: float
    phase_surprise: float
    cusum_stat: float
    alarm: bool
    command_stop: bool


class UnprotectedBaselineEstimator:
    """
    Baseline cooperative V2X estimator: uses camera when visible and trusts
    incoming V2X SPaT directly during visual occlusion (no cyber gating).
    """

    def __init__(self, dt: float = 0.2):
        self.dt = dt
        self.est_phase = "RED"
        self.est_remaining_s = 15.0

    def update(self, obs: StepObservation, distance_m: float, speed_mps: float) -> EstimatorOutput:
        self.est_remaining_s = max(0.0, self.est_remaining_s - self.dt)
        if not obs.occluded and obs.cam_phase is not None:
            self.est_phase = obs.cam_phase
            if obs.spat_received and obs.spat_remaining_s is not None and obs.spat_phase == obs.cam_phase:
                self.est_remaining_s = obs.spat_remaining_s
        elif obs.spat_received and obs.spat_phase is not None and obs.spat_remaining_s is not None:
            # Blindly trusts V2X SPaT under visual occlusion
            self.est_phase = obs.spat_phase
            self.est_remaining_s = obs.spat_remaining_s

        # Stop if estimated phase is RED/YELLOW (or GREEN about to expire before reaching stopbar)
        tti = distance_m / max(speed_mps, 1.0)
        command_stop = (self.est_phase != "GREEN") or (self.est_remaining_s < min(tti, 4.5))
        probs = {p: (1.0 if p == self.est_phase else 0.0) for p in PHASES}
        return EstimatorOutput(
            est_phase=self.est_phase,
            est_remaining_s=self.est_remaining_s,
            phase_probs=probs,
            nis=0.0,
            phase_surprise=0.0,
            cusum_stat=0.0,
            alarm=False,
            command_stop=command_stop,
        )


class ResilientBayesianKalmanDetector:
    """
    Physics-informed coupled Bayesian-Kalman SPaT estimator with:
      1. 1D Kalman filter tracking remaining phase duration r_t
      2. Discrete Bayesian phase belief P(p_t | H_t) propagated with
         time-conditioned phase transition priors
      3. Normalized Innovation Squared (NIS) + Bayesian Phase Surprise +
         two-sided drift CUSUM to detect abrupt and stealthy SPaT spoofing
      4. Conservative fail-safe stopping under confirmed V2X compromise
    """

    def __init__(
        self,
        dt: float = 0.2,
        process_var_q: float = 0.012,
        spat_meas_var_r: float = 0.06,
        nis_gate: float = 10.83,       # ~99.9% chi-square(1) threshold
        cusum_drift_k: float = 0.85,
        cusum_alarm_h: float = 6.0,
        surprise_alarm: float = 3.5,
    ):
        self.dt = dt
        self.q = process_var_q
        self.r_spat = spat_meas_var_r
        self.nis_gate = nis_gate
        self.cusum_k = cusum_drift_k
        self.cusum_h = cusum_alarm_h
        self.surprise_alarm = surprise_alarm

        self.initialized = False
        self.phase_probs: Dict[str, float] = {p: 1.0 / 3.0 for p in PHASES}
        self.r_hat: float = 15.0
        self.p_var: float = 4.0

        self.cusum_pos: float = 0.0
        self.cusum_neg: float = 0.0
        self.cusum_energy: float = 0.0
        self.alarm_latched: bool = False
        self.trust_score: float = 1.0

    def _predict_step(self) -> Tuple[Dict[str, float], float, float]:
        """Propagate coupled Bayesian phase belief and Kalman remaining time."""
        r_pred = self.r_hat - self.dt
        p_pred = self.p_var + self.q
        dom_prev = max(self.phase_probs, key=self.phase_probs.get)

        if r_pred <= 0.0:
            # Nominal phase wrap completed
            next_p = NEXT_PHASE[dom_prev]
            r_pred = PHASE_DURATIONS[next_p] + r_pred
            p_pred = min(p_pred + 0.08, 2.5)
            new_probs = {p: 1e-4 for p in PHASES}
            new_probs[next_p] = 0.96
            new_probs[dom_prev] = 0.0399
        else:
            # Smooth boundary transition probability near r_pred -> 0
            std_b = max(math.sqrt(p_pred + self.r_spat), 0.45)
            p_next = 0.5 * math.erfc(r_pred / (math.sqrt(2.0) * std_b))
            new_probs = {p: 0.0 for p in PHASES}
            for p in PHASES:
                new_probs[p] += self.phase_probs[p] * (1.0 - p_next)
                new_probs[NEXT_PHASE[p]] += self.phase_probs[p] * p_next
            eps = 1e-4
            total = sum(new_probs.values()) + 3.0 * eps
            new_probs = {p: (new_probs[p] + eps) / total for p in PHASES}

        return new_probs, r_pred, p_pred

    def _bayesian_camera_update(self, probs: Dict[str, float], cam_phase: str, acc: float = 0.96) -> Dict[str, float]:
        wrong = (1.0 - acc) / 2.0
        unnorm = {p: probs[p] * (acc if p == cam_phase else wrong) for p in PHASES}
        s = sum(unnorm.values())
        return {p: unnorm[p] / s for p in PHASES}

    def _is_near_boundary_transition(self, dom_phase: str, spat_phase: str, r_pred: float, spat_rem: float) -> Tuple[bool, float]:
        """
        Check whether a 1-step phase mismatch is simply benign timing jitter
        across a nominal phase boundary (e.g., r_pred ≈ 0.3s vs. SPaT already wrapped).
        Returns (is_benign_boundary, effective_innovation_s).
        """
        # Case A: SPaT transitioned to NEXT_PHASE slightly ahead of our prediction
        if spat_phase == NEXT_PHASE[dom_phase] and r_pred < 1.8:
            eff_nu = (PHASE_DURATIONS[spat_phase] - spat_rem) + r_pred
            if abs(eff_nu) < 2.0:
                return True, -eff_nu
        # Case B: Our prediction wrapped to dom_phase slightly ahead of SPaT (still in prev phase)
        if NEXT_PHASE[spat_phase] == dom_phase and (PHASE_DURATIONS[dom_phase] - r_pred) < 1.8:
            eff_nu = (PHASE_DURATIONS[dom_phase] - r_pred) + spat_rem
            if abs(eff_nu) < 2.0:
                return True, eff_nu
        return False, 0.0

    def update(self, obs: StepObservation, distance_m: float, speed_mps: float) -> EstimatorOutput:
        # Step 0: Warm-start during clean pre-occlusion approach
        if not self.initialized:
            if (not obs.occluded) and obs.cam_phase is not None:
                self.phase_probs = self._bayesian_camera_update(self.phase_probs, obs.cam_phase)
                if obs.spat_received and obs.spat_phase == obs.cam_phase and obs.spat_remaining_s is not None:
                    self.r_hat = obs.spat_remaining_s
                    self.p_var = self.r_spat
                    self.initialized = True
            est_p = max(self.phase_probs, key=self.phase_probs.get)
            return EstimatorOutput(
                est_phase=est_p,
                est_remaining_s=self.r_hat,
                phase_probs=dict(self.phase_probs),
                nis=0.0,
                phase_surprise=0.0,
                cusum_stat=0.0,
                alarm=False,
                command_stop=(est_p != "GREEN"),
            )

        # Step 1: Physics-informed prediction
        dom_before_cam = max(self.phase_probs, key=self.phase_probs.get)
        pred_probs, r_pred, p_pred = self._predict_step()
        dom_after_pred = max(pred_probs, key=pred_probs.get)

        # Step 2: Camera update whenever line-of-sight is unoccluded
        if (not obs.occluded) and obs.cam_phase is not None:
            pred_probs = self._bayesian_camera_update(pred_probs, obs.cam_phase)
            dom_after_cam = max(pred_probs, key=pred_probs.get)
            # Keep r_pred phase-synchronized if camera observes boundary transition 1 step early/late
            if dom_after_cam == NEXT_PHASE[dom_after_pred] and r_pred < 1.8:
                r_pred = PHASE_DURATIONS[dom_after_cam] - max(0.0, 0.2 - r_pred)
                p_pred = max(p_pred, 0.25)
            elif NEXT_PHASE[dom_after_cam] == dom_after_pred and (PHASE_DURATIONS[dom_after_pred] - r_pred) < 1.8:
                r_pred = max(0.05, 0.2 - (PHASE_DURATIONS[dom_after_pred] - r_pred))
                p_pred = max(p_pred, 0.25)

        # Step 3: Evaluate V2X SPaT consistency against physical prediction
        nis = 0.0
        phase_surprise = 0.0
        accept_spat = False
        dom_phase = max(pred_probs, key=pred_probs.get)

        if obs.spat_received and obs.spat_phase is not None and obs.spat_remaining_s is not None:
            s_innov = p_pred + self.r_spat
            near_boundary, boundary_nu = self._is_near_boundary_transition(
                dom_phase, obs.spat_phase, r_pred, obs.spat_remaining_s
            )

            if obs.spat_phase == dom_phase:
                p_prior = max(pred_probs[obs.spat_phase], 1e-5)
                phase_surprise = -math.log(p_prior)
                nu = obs.spat_remaining_s - r_pred
                z_norm = nu / math.sqrt(s_innov)
                nis = (nu * nu) / s_innov
            elif near_boundary:
                phase_surprise = 0.2
                nu = boundary_nu
                z_norm = nu / math.sqrt(s_innov)
                nis = (nu * nu) / s_innov
            else:
                p_prior = max(pred_probs[obs.spat_phase], 1e-5)
                phase_surprise = -math.log(p_prior)
                z_norm = 4.5
                nis = 20.0

            # Update two-sided drift CUSUM + energy CUSUM
            self.cusum_pos = max(0.0, self.cusum_pos + z_norm - self.cusum_k)
            self.cusum_neg = max(0.0, self.cusum_neg - z_norm - self.cusum_k)
            instant_score = 0.35 * min(nis, 14.0) + 0.75 * min(phase_surprise, 8.0)
            self.cusum_energy = max(0.0, self.cusum_energy + instant_score - 1.9)

            cusum_stat = max(self.cusum_pos, self.cusum_neg, self.cusum_energy)

            packet_anomalous = (nis > self.nis_gate) or (phase_surprise > self.surprise_alarm)
            if packet_anomalous or (cusum_stat > self.cusum_h):
                self.trust_score = max(0.0, self.trust_score - 0.35)
                if cusum_stat > self.cusum_h:
                    self.alarm_latched = True
            else:
                self.trust_score = min(1.0, self.trust_score + 0.05)
                if not self.alarm_latched:
                    accept_spat = True
        else:
            cusum_stat = max(self.cusum_pos, self.cusum_neg, self.cusum_energy)

        # Step 4: Selective Measurement Update (reject spoofed V2X SPaT!)
        if accept_spat and obs.spat_remaining_s is not None and obs.spat_phase is not None:
            s_innov = p_pred + self.r_spat
            if obs.spat_phase == dom_phase:
                k_gain = p_pred / s_innov
                r_post = r_pred + k_gain * (obs.spat_remaining_s - r_pred)
                p_post = (1.0 - k_gain) * p_pred
                post_probs = self._bayesian_camera_update(pred_probs, obs.spat_phase, acc=0.88)
            else:
                # Benign boundary wrap confirmed by SPaT
                r_post = obs.spat_remaining_s
                p_post = self.r_spat
                post_probs = {p: 0.02 for p in PHASES}
                post_probs[obs.spat_phase] = 0.96
        else:
            r_post = r_pred
            p_post = min(p_pred, 3.0)
            post_probs = pred_probs

        self.r_hat = r_post
        self.p_var = p_post
        self.phase_probs = post_probs

        est_phase = max(self.phase_probs, key=self.phase_probs.get)

        # Step 5: Safety-critical Fail-Safe Decision Policy
        # Require high posterior confidence in GREEN + sufficient remaining time.
        # Under confirmed V2X compromise during visual occlusion, default to safe stop
        # unless internal physics-propagated P(GREEN) > 0.92 with large margin.
        tti = distance_m / max(speed_mps, 1.0)
        p_green = self.phase_probs["GREEN"]
        safety_margin = 2.0 * math.sqrt(self.p_var)

        if self.alarm_latched and obs.occluded:
            command_stop = (p_green < 0.92) or ((self.r_hat - safety_margin) < min(tti + 1.5, 6.0))
        else:
            command_stop = (p_green < 0.80) or ((self.r_hat - safety_margin) < min(tti, 4.5))

        return EstimatorOutput(
            est_phase=est_phase,
            est_remaining_s=self.r_hat,
            phase_probs=dict(self.phase_probs),
            nis=nis,
            phase_surprise=phase_surprise,
            cusum_stat=cusum_stat,
            alarm=self.alarm_latched,
            command_stop=command_stop,
        )
