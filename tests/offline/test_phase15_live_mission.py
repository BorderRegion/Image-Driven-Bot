#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "phase15_combat_live_mission.py"


class Phase15LiveMissionTests(unittest.TestCase):
    def run_script(self, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        merged_env = os.environ.copy()
        if env:
            merged_env.update(env)
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=str(ROOT),
            env=merged_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def test_live_requires_danger_confirmation(self) -> None:
        result = self.run_script("--live", "--check-config")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--i-understand-this-can-move-robot", result.stderr)

    def test_live_requires_operator_confirmation(self) -> None:
        result = self.run_script("--live", "--i-understand-this-can-move-robot", "--check-config")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--operator-confirms-robot-is-safe", result.stderr)

    def test_check_config_uses_trigger_source_port(self) -> None:
        result = self.run_script(
            "--live",
            "--i-understand-this-can-move-robot",
            "--operator-confirms-robot-is-safe",
            "--check-config",
            env={"COMBAT_ROBOT_TRIGGER_SOURCE": "/dev/ttyAMA0"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["dry_run"])
        self.assertEqual(payload["serial_port"], "/dev/ttyAMA0")

    def test_dry_run_check_config_does_not_require_live_flags(self) -> None:
        result = self.run_script("--check-config")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["serial_port"], "/dev/ttyAMA0")
        self.assertEqual(payload["camera"]["width"], 1280)
        self.assertEqual(payload["camera"]["height"], 720)
        self.assertEqual(payload["camera"]["fps"], 30)
        self.assertEqual(payload["camera"]["fourcc"], "MJPG")
        self.assertEqual(payload["field"]["length_m"], 2.5)
        self.assertEqual(payload["field"]["width_m"], 2.5)
        self.assertEqual(payload["objects"]["pillar"]["width_m"], 0.18)
        self.assertEqual(payload["objects"]["pillar"]["depth_m"], 0.15)
        self.assertEqual(payload["objects"]["pillar"]["height_m"], 0.37)
        self.assertEqual(payload["class_names"], ["pillar", "gong", "qrcode", "label"])
        self.assertTrue(payload["distance_estimation"]["runtime_model"]["enabled"])
        self.assertFalse(payload["distance_estimation"]["calibrated"])
        self.assertEqual(payload["hit_judge"]["delay_frames"], 2)
        self.assertFalse(payload["runtime_safety_monitor"]["enabled"])
        self.assertEqual(payload["motion_settle"]["settle_after_motion_s"], 1.2)
        self.assertEqual(payload["motion_settle"]["settle_after_voice_s"], 0.25)
        self.assertEqual(payload["motion_settle"]["settle_after_short_turn_s"], 0.18)
        self.assertEqual(payload["motion_settle"]["settle_after_drive_s"], 0.16)
        self.assertEqual(payload["motion_settle"]["flush_frames_after_motion"], 1)
        self.assertEqual(payload["visual_servo"]["max_pillar_search_steps"], 48)
        self.assertEqual(payload["visual_servo"]["max_gong_search_steps"], 48)
        self.assertEqual(payload["visual_servo"]["center_deadband_px"], 70.0)
        self.assertEqual(payload["visual_servo"]["turn_step_ms"], 55)
        self.assertEqual(payload["visual_servo"]["min_turn_step_ms"], 20)
        self.assertEqual(payload["visual_servo"]["search_step_ms"], 120)
        self.assertEqual(payload["visual_servo"]["forward_step_ms"], 210)
        self.assertEqual(payload["visual_servo"]["fine_forward_step_ms"], 200)
        self.assertEqual(payload["visual_servo"]["orbit_speed"], 24)
        self.assertEqual(payload["visual_servo"]["orbit_step_ms"], 900)
        self.assertEqual(payload["visual_servo"]["orbit_turn"], 125)
        self.assertEqual(payload["visual_servo"]["orbit_forward_bias_deg"], 20)
        self.assertEqual(payload["visual_servo"]["orbit_left_angle_deg"], 260)
        self.assertEqual(payload["visual_servo"]["orbit_right_angle_deg"], 100)
        self.assertEqual(payload["visual_servo"]["orbit_radius_adjust_deg"], 20)
        self.assertEqual(payload["visual_servo"]["orbit_recenter_deadband_ratio"], 0.09)
        self.assertEqual(payload["visual_servo"]["orbit_recenter_deadband_min_px"], 110.0)
        self.assertEqual(payload["visual_servo"]["label_orbit_coarse_after_steps"], 8)
        self.assertEqual(payload["visual_servo"]["label_orbit_coarse_step_ms"], 900)
        self.assertEqual(payload["visual_servo"]["label_orbit_coarse_speed"], 24)
        self.assertEqual(payload["visual_servo"]["label_refine_orbit_step_ms"], 240)
        self.assertEqual(payload["visual_servo"]["label_refine_orbit_speed"], 24)
        self.assertEqual(payload["visual_servo"]["label_refine_orbit_turn"], 125)
        self.assertEqual(payload["visual_servo"]["label_refine_min_step_ms"], 110)
        self.assertEqual(payload["visual_servo"]["label_refine_tilt_step_gain"], 0.55)
        self.assertEqual(payload["visual_servo"]["label_refine_flip_confirm_frames"], 2)
        self.assertEqual(payload["visual_servo"]["label_backstep_min_seen_frames"], 1)
        self.assertEqual(payload["visual_servo"]["label_backstep_cooldown_steps"], 8)
        self.assertEqual(payload["visual_servo"]["max_label_orbit_steps"], 64)
        self.assertEqual(payload["visual_servo"]["max_label_orbit_total_steps"], 120)
        self.assertEqual(payload["visual_servo"]["max_label_orbit_recoveries"], 2)
        self.assertEqual(payload["visual_servo"]["label_gate_force_ocr_steps"], 8)
        self.assertEqual(payload["visual_servo"]["label_ocr_defer_frames"], 2)
        self.assertEqual(payload["visual_servo"]["label_ocr_no_tilt_defer_frames"], 5)
        self.assertEqual(payload["visual_servo"]["label_ocr_no_tilt_force_after_ready_frames"], 10)
        self.assertEqual(payload["visual_servo"]["label_ocr_min_frontality_score"], 0.45)
        self.assertEqual(payload["visual_servo"]["label_ocr_frontality_force_after_ready_frames"], 10)
        self.assertEqual(payload["visual_servo"]["label_ocr_force_after_ready_frames"], 12)
        self.assertEqual(payload["visual_servo"]["label_ocr_max_tilt_deg"], 8.0)
        self.assertEqual(payload["visual_servo"]["pillar_recovery_full_turn_steps"], 24)
        self.assertEqual(payload["visual_servo"]["max_ocr_angle_recoveries"], 4)
        self.assertEqual(payload["visual_servo"]["ocr_recovery_orbit_steps"], 2)
        self.assertEqual(payload["visual_servo"]["wall_escape_step_ms"], 180)
        self.assertEqual(payload["visual_servo"]["pillar_stop_distance_cm"], 35.0)
        self.assertEqual(payload["visual_servo"]["pillar_standoff_min_cm"], 24.0)
        self.assertEqual(payload["visual_servo"]["pillar_standoff_max_cm"], 38.0)
        self.assertEqual(payload["visual_servo"]["thrust_gong_stop_area"], 360000.0)
        self.assertEqual(payload["visual_servo"]["gong_stop_area_ratio"], 0.10)
        self.assertEqual(payload["visual_servo"]["thrust_gong_stop_area_ratio"], 0.16)
        self.assertEqual(payload["visual_servo"]["max_stop_area_ratio"], 0.88)
        self.assertEqual(payload["visual_servo"]["label_min_conf"], 0.22)
        self.assertFalse(payload["visual_servo"]["wall_safety_enabled"])
        self.assertEqual(payload["visual_servo"]["wall_safety_distance_cm"], 40.0)
        self.assertTrue(payload["visual_servo"]["wall_soft_limit_enabled"])
        self.assertEqual(payload["visual_servo"]["wall_soft_slow_distance_cm"], 55.0)
        self.assertEqual(payload["visual_servo"]["wall_soft_escape_distance_cm"], 38.0)
        self.assertEqual(payload["visual_servo"]["wall_soft_forward_cap_ms"], 140)
        self.assertEqual(payload["visual_servo"]["wall_mounted_near_wall_cm"], 45.0)
        self.assertEqual(payload["visual_servo"]["wall_mounted_clear_wall_cm"], 50.0)
        self.assertEqual(payload["visual_servo"]["wall_floor_near_line_y_norm"], 0.78)
        self.assertEqual(payload["visual_servo"]["wall_floor_clear_line_y_norm"], 0.72)
        self.assertTrue(payload["visual_servo"]["wall_stale_fallback_enabled"])
        self.assertEqual(payload["visual_servo"]["wall_stale_max_age_frames"], 30)
        self.assertEqual(payload["visual_servo"]["wall_stale_forward_decay_cm_per_100ms"], 6.0)
        self.assertEqual(payload["visual_servo"]["wall_unknown_forward_cap_after_steps"], 1)
        self.assertEqual(payload["visual_servo"]["max_target_lost_frames"], 6)
        self.assertEqual(payload["visual_servo"]["direction_flip_deadband_ratio"], 1.3)
        self.assertEqual(payload["visual_servo"]["direction_flip_confirm_frames"], 2)
        self.assertEqual(payload["visual_servo"]["distance_trust_max_age_frames"], 2)
        self.assertEqual(payload["visual_servo"]["distance_stop_confirm_frames"], 2)
        self.assertEqual(payload["visual_servo"]["visual_close_min_cues"], 2)
        self.assertEqual(payload["visual_servo"]["visual_close_confirm_frames"], 2)
        self.assertEqual(payload["visual_servo"]["fine_forward_stable_frames_required"], 1)
        self.assertEqual(payload["visual_servo"]["fine_steer_speed"], 24)
        self.assertEqual(payload["visual_servo"]["gong_steer_speed"], 30)
        self.assertEqual(payload["visual_servo"]["fine_steer_turn_max"], 180)
        self.assertEqual(payload["visual_servo"]["fine_steer_max_offset_ratio"], 0.30)
        self.assertTrue(payload["visual_servo"]["calibrated_forward_enabled"])
        self.assertEqual(payload["visual_servo"]["calibrated_forward_angle"], 347)
        self.assertEqual(payload["visual_servo"]["calibrated_forward_speed"], 50)
        self.assertEqual(payload["visual_servo"]["calibrated_forward_turn"], -40)
        self.assertEqual(payload["visual_servo"]["calibrated_forward_reference_speed"], 50)
        self.assertEqual(payload["visual_servo"]["strafe_left_angle"], 90)
        self.assertEqual(payload["visual_servo"]["strafe_right_angle"], 270)
        self.assertFalse(payload["visual_servo"]["fine_turn_control_enabled"])
        self.assertEqual(payload["visual_servo"]["fine_turn_speed"], 0)
        self.assertEqual(payload["visual_servo"]["fine_turn_step_ms"], 180)
        self.assertEqual(payload["visual_servo"]["fine_turn_min_turn"], 12)
        self.assertEqual(payload["visual_servo"]["fine_turn_max_turn"], 90)
        self.assertEqual(payload["visual_servo"]["gong_center_deadband_px"], 45.0)
        self.assertTrue(payload["visual_servo"]["gong_commit_enabled"])
        self.assertFalse(payload["visual_servo"]["gong_arc_steer_enabled"])
        self.assertEqual(payload["visual_servo"]["gong_align_deadband_px"], 85.0)
        self.assertEqual(payload["visual_servo"]["gong_commit_far_ms"], 1000)
        self.assertEqual(payload["visual_servo"]["gong_commit_mid_ms"], 550)
        self.assertEqual(payload["visual_servo"]["gong_commit_near_ms"], 220)
        self.assertEqual(payload["visual_servo"]["qrcode_scan_stop_area_ratio"], 0.008)
        self.assertEqual(payload["visual_servo"]["qrcode_approach_step_ms"], 550)
        self.assertTrue(payload["visual_servo"]["pillar_commit_enabled"])
        self.assertEqual(payload["visual_servo"]["pillar_align_deadband_px"], 80.0)
        self.assertEqual(payload["visual_servo"]["pillar_align_confirm_frames"], 1)
        self.assertEqual(payload["visual_servo"]["pillar_commit_far_ms"], 550)
        self.assertEqual(payload["visual_servo"]["pillar_commit_mid_ms"], 420)
        self.assertEqual(payload["visual_servo"]["pillar_commit_near_ms"], 220)
        self.assertEqual(payload["visual_servo"]["pillar_commit_far_distance_cm"], 65.0)
        self.assertEqual(payload["visual_servo"]["pillar_commit_near_distance_cm"], 48.0)
        self.assertEqual(payload["visual_servo"]["pillar_commit_distance_margin_cm"], 5.0)
        self.assertIn("camera_focal_length_px", payload["visual_servo"])
        self.assertIn("qr_code_side_mm", payload["visual_servo"])
        self.assertIn("calibrated_forward_profiles", payload["visual_servo"])
        self.assertEqual(payload["visual_servo"]["qr_view_step_ms"], 160)
        self.assertEqual(payload["visual_servo"]["qr_view_speed"], 16)
        self.assertEqual(payload["visual_servo"]["qr_view_turn"], 90)
        self.assertEqual(payload["visual_servo"]["qr_view_center_deadband_ratio"], 0.75)
        self.assertEqual(payload["visual_servo"]["qr_view_tilt_threshold_deg"], 10.0)
        self.assertEqual(payload["visual_servo"]["qr_view_wall_escape_distance_cm"], 38.0)
        self.assertEqual(payload["visual_servo"]["qr_mismatch_backoff_ms"], 550)
        self.assertEqual(payload["visual_servo"]["qr_mismatch_search_step_ms"], 260)
        self.assertEqual(payload["visual_servo"]["distance_feature_min_overlap"], 0.3)
        self.assertEqual(payload["visual_servo"]["max_forward_step_ms"], 300)
        self.assertEqual(payload["visual_servo"]["forward_step_growth_ms"], 50)
        self.assertEqual(payload["visual_servo"]["forward_stable_growth_frames"], 1)
        self.assertFalse(payload["visual_servo"]["allow_pillar_forward_steer_without_distance"])
        self.assertTrue(payload["visual_servo"]["pillar_bbox_distance_enabled"])
        self.assertEqual(payload["visual_servo"]["pillar_bbox_distance_sample_count"], 8)
        self.assertEqual(payload["visual_servo"]["min_target_confirm_frames"], 2)
        self.assertEqual(payload["visual_servo"]["gong_confirm_frames_required"], 1)
        self.assertEqual(payload["visual_servo"]["attack_stable_frames_required"], 1)
        self.assertEqual(payload["visual_servo"]["qr_mismatch_search_steps"], 3)
        self.assertEqual(payload["visual_servo"]["wall_recovery_search_steps"], 3)
        self.assertEqual(payload["visual_servo"]["qr_mismatch_anchor_release_steps"], 12)
        self.assertEqual(payload["visual_servo"]["gong_exclusion_radius_px"], 260.0)


if __name__ == "__main__":
    unittest.main()
