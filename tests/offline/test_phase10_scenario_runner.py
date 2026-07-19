#!/usr/bin/env python3
from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.task.scenario_runner import built_in_scenario, run_state_scenario


class Phase10ScenarioRunnerTests(unittest.TestCase):
    def test_success_chop_gong1_reaches_success(self) -> None:
        run = run_state_scenario("success_chop_gong1", built_in_scenario("success_chop_gong1"))

        self.assertEqual(run.final_state, "success")
        self.assertIn("pk", run.commands)
        self.assertIn("hit_judge", [record.state for record in run.records])
        self.assertEqual(run.records[-1].context["attack_attempts"], 1)

    def test_qr_mismatch_excludes_wrong_gong_before_attack(self) -> None:
        run = run_state_scenario("qr_mismatch_then_success", built_in_scenario("qr_mismatch_then_success"))

        mismatch = next(record for record in run.records if record.name == "qr mismatches target")
        attack = next(record for record in run.records if record.name == "execute attack")
        self.assertEqual(run.final_state, "success")
        self.assertEqual(mismatch.context["excluded_gong_ids"], [1])
        self.assertNotIn("cj", [record.command for record in run.records[: attack.index]])
        self.assertIn("cj", run.commands)
        self.assertEqual(run.records[-1].context["confirmed_gong_id"], 2)

    def test_hit_retry_attacks_twice_and_succeeds(self) -> None:
        run = run_state_scenario("hit_retry_then_success", built_in_scenario("hit_retry_then_success"))

        self.assertEqual(run.final_state, "success")
        self.assertEqual(run.commands.count("pk"), 2)
        self.assertIn("bw200", run.commands)
        self.assertEqual(run.records[-1].context["attack_attempts"], 2)

    def test_repeated_hit_failure_stops_at_error(self) -> None:
        run = run_state_scenario("hit_fail_to_error", built_in_scenario("hit_fail_to_error"))

        self.assertEqual(run.final_state, "error")
        self.assertEqual(run.commands.count("pk"), 3)
        self.assertEqual(run.records[-1].context["attack_attempts"], 3)
        self.assertEqual(run.records[-1].context["last_error"], "max attack attempts reached")
        self.assertEqual(run.records[-1].command, "st")


if __name__ == "__main__":
    unittest.main()
