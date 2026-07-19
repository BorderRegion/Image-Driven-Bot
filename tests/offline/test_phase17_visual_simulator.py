#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def load_simulator_module():
    spec = importlib.util.spec_from_file_location(
        "phase17_visual_simulator",
        ROOT / "scripts" / "phase17_visual_simulator.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class VisualSimulatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sim = load_simulator_module()

    def test_command_kinematics_follow_lower_controller_convention(self) -> None:
        pose = self.sim.Pose(1.25, 1.25, math.radians(90.0))
        kin = self.sim.SimKinematics(forward_speed_mps=1.0, turn_speed_deg_s=90.0)

        moved = self.sim.apply_command(pose, "fw1000", 2.5, kin)
        self.assertGreater(moved.y, pose.y)

        clockwise = self.sim.apply_command(pose, "cw1000", 2.5, kin)
        counterclockwise = self.sim.apply_command(pose, "cc1000", 2.5, kin)
        self.assertAlmostEqual(math.degrees(clockwise.yaw_rad), 0.0, delta=0.01)
        self.assertAlmostEqual(math.degrees(counterclockwise.yaw_rad), 180.0, delta=0.01)

        right_90 = self.sim.apply_command(pose, "s90", 2.5, kin)
        left_90 = self.sim.apply_command(pose, "n90", 2.5, kin)
        self.assertAlmostEqual(math.degrees(right_90.yaw_rad), 0.0, delta=0.01)
        self.assertAlmostEqual(math.degrees(left_90.yaw_rad), 180.0, delta=0.01)

        strafe_left = self.sim.apply_command(pose, "mv90,100,0,1000", 2.5, kin)
        strafe_right = self.sim.apply_command(pose, "mv270,100,0,1000", 2.5, kin)
        calibrated_forward = self.sim.apply_command(pose, "mv347,50,-40,1000", 2.5, kin)
        self.assertLess(strafe_left.x, pose.x)
        self.assertGreater(strafe_right.x, pose.x)
        self.assertAlmostEqual(calibrated_forward.x, pose.x, delta=0.04)
        self.assertGreater(calibrated_forward.y, pose.y)
        self.assertAlmostEqual(math.degrees(calibrated_forward.yaw_rad), math.degrees(pose.yaw_rad), delta=0.01)

    def test_projection_respects_label_facing(self) -> None:
        pose = self.sim.Pose(1.25, 0.35, math.radians(90.0))
        visible = self.sim.WorldObject("label", "label", 1.25, 1.25, 0.13, 0.09, facing_deg=270.0)
        hidden = self.sim.WorldObject("label", "label", 1.25, 1.25, 0.13, 0.09, facing_deg=90.0)
        self.assertTrue(self.sim.surface_faces_robot(visible, pose, 72.0))
        self.assertFalse(self.sim.surface_faces_robot(hidden, pose, 72.0))

    def test_default_scenarios_include_stress_cases(self) -> None:
        names = {scenario.name for scenario in self.sim.build_default_scenarios()}
        for expected in {
            "nominal_visible_label",
            "label_behind_requires_orbit",
            "far_start_camera_latency",
            "untrusted_close_distance",
            "qr_mismatch_then_correct",
            "complex_board_rehearsal",
            "severe_noise_timeout",
            "adjacent_wall_gongs_corner_pressure",
            "opposite_wall_gongs_search_turnaround",
            "same_wall_corner_gong_no_rush",
            "complex_mixed_wall_field_rehearsal",
        }:
            self.assertIn(expected, names)

    def test_calibrated_orbit_uses_pillar_center_when_available(self) -> None:
        pose = self.sim.Pose(1.25, 0.82, math.radians(90.0))
        before_radius = math.hypot(pose.x - 1.25, pose.y - 1.25)

        moved = self.sim.apply_command(
            pose,
            "mv260,24,125,900",
            2.5,
            self.sim.SimKinematics(),
            orbit_center=(1.25, 1.25),
        )

        after_radius = math.hypot(moved.x - 1.25, moved.y - 1.25)
        self.assertAlmostEqual(after_radius, before_radius, delta=0.02)
        self.assertAlmostEqual(math.degrees(moved.yaw_rad), 45.0, delta=0.5)

    def test_wall_mounted_gongs_can_face_different_walls(self) -> None:
        config = self.sim.ScenarioConfig(
            name="unit_wall_gongs",
            description="unit",
            seed=1,
            gong1_x_m=1.25,
            gong1_y_m=2.38,
            gong1_facing_deg=270.0,
            gong2_x_m=2.36,
            gong2_y_m=1.25,
            gong2_facing_deg=180.0,
        )
        objects = {obj.name: obj for obj in self.sim.make_world_objects(config)}
        self.assertEqual(objects["gong1"].facing_deg, 270.0)
        self.assertEqual(objects["gong2"].facing_deg, 180.0)

        pose = self.sim.Pose(1.75, 1.25, math.radians(0.0))
        self.assertLess(abs(self.sim.signed_surface_view_angle_deg(objects["gong2"].facing_deg, objects["gong2"].x, objects["gong2"].y, pose)), 10.0)

    def test_analyzer_warns_when_gong_approach_rushes_wall(self) -> None:
        config = self.sim.ScenarioConfig(name="unit_wall_warning", description="unit", seed=1)
        records = [
            {
                "state": self.sim.TaskState.APPROACH_GONG.value,
                "command": "fw300",
                "nearest_wall_cm": 24.0,
                "pose_after": {"x_m": 1.25, "y_m": 2.26},
                "distance": {},
                "ocr": {},
                "qr": {},
                "detections": [],
            }
        ]

        warnings = self.sim.analyze_run(config, records)
        self.assertIn("forward gong/QR command entered the near-wall band (<15 cm body clearance)", warnings)

    def test_runs_single_scenario_and_writes_report_files(self) -> None:
        scenario = replace(self.sim.build_default_scenarios()[0], max_frames=8)
        runs = self.sim.run_scenarios([scenario], quiet=True)
        self.assertEqual(len(runs), 1)
        self.assertGreater(len(runs[0].records), 0)
        self.assertEqual(runs[0].records[0]["previous_state"], "init")

        with tempfile.TemporaryDirectory(prefix="combat_sim_test_") as tmp:
            paths = self.sim.write_outputs(runs, Path(tmp))
            self.assertTrue(paths["summary"].exists())
            self.assertTrue(paths["html"].exists())
            self.assertIn("Combat Robot Visual Simulator", paths["html"].read_text(encoding="utf-8"))


class BlindCommitSimulationTests(unittest.TestCase):
    def test_calibrated_gong_flow_succeeds_without_zero_speed_mv_spin(self) -> None:
        """With focal/QR-side calibration enabled, the reflective-gong
        scenario should still complete and the gong phases must not emit
        mv0,0 spin commands. QR-metric blind commit itself is covered by
        the direct state-machine tests where QR corner points are explicit."""
        sim = load_simulator_module()
        phase15 = sim.load_phase15_helpers()
        settings = phase15.load_runtime_settings(sim.ROOT)
        motion_config = sim.blind_commit_calibrated_config(
            phase15.build_motion_config(settings["thresholds"])
        )
        scenario = next(
            config for config in sim.build_default_scenarios() if config.name == "distance_blind_reflective_gong"
        )
        run = sim.run_one_scenario(scenario, phase15, motion_config)

        self.assertTrue(run.success, run.final_state)
        commands = [str(record.get("command") or "") for record in run.records]
        self.assertFalse(any(command.startswith("mv0,0,") for command in commands))


if __name__ == "__main__":
    unittest.main()
