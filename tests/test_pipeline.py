"""Unit tests for V2X/SPaT spoofing detection and safe-stop resilience."""
import unittest

from run_benchmark import run_episode
from src.attacks import (
    BenignChannel,
    CountdownDriftAttack,
    FalseGreenOcclusionAttack,
    IntermittentStealthyAttack,
    ReplaySpatAttack,
)
from src.signal_sim import SimConfig


class TestV2XSpatResilience(unittest.TestCase):
    def test_benign_low_false_alarm(self):
        cfg = SimConfig()
        alarms = 0
        for seed in range(40):
            m, _ = run_episode(BenignChannel(), cfg, seed=seed)
            if m["alarm_triggered"]:
                alarms += 1
        self.assertLessEqual(alarms / 40.0, 0.05)

    def test_false_green_detected_and_safe(self):
        cfg = SimConfig()
        m, _ = run_episode(FalseGreenOcclusionAttack(), cfg, seed=42)
        self.assertTrue(m["detected"])
        self.assertIsNotNone(m["mttd_s"])
        self.assertLessEqual(m["mttd_s"], 1.5)
        self.assertFalse(m["res_rlv"])

    def test_all_attacks_high_detection(self):
        cfg = SimConfig()
        for atk in (CountdownDriftAttack(), ReplaySpatAttack(), IntermittentStealthyAttack()):
            dets = 0
            for seed in range(25):
                m, _ = run_episode(atk, cfg, seed=500 + seed)
                if m["detected"]:
                    dets += 1
            self.assertGreaterEqual(dets / 25.0, 0.85, f"Low detection for {atk.name}")


if __name__ == "__main__":
    unittest.main()
