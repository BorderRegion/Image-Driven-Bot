#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.task.runtime_log import render_runtime_summary, summarize_runtime_log, summarize_runtime_records


class Phase9RuntimeLogTests(unittest.TestCase):
    def test_summarizes_runtime_records(self) -> None:
        records = [
            {
                "frame": 0,
                "source_image": "frame_000.jpg",
                "infer_ms": 50.0,
                "detections": [{"class": "pillar"}, {"class": "label"}],
                "safety": {"safe": True, "reason": "ok", "command": None},
                "bridge": {"ocr_attempted": False, "qr_attempted": False, "hit_attempted": False},
                "state": {
                    "previous": "init",
                    "current": "search_pillar",
                    "reason": "init complete",
                    "command": None,
                },
            },
            {
                "frame": 1,
                "source_image": None,
                "infer_ms": 25.0,
                "detections": [{"class": "pillar"}],
                "safety": {"safe": True, "reason": "ok", "command": None},
                "bridge": {"ocr_attempted": True, "ocr_error": "missing label"},
                "state": {
                    "previous": "search_pillar",
                    "current": "approach_pillar",
                    "reason": "search pillar",
                    "command": "st",
                },
            },
        ]

        summary = summarize_runtime_records(records)

        self.assertEqual(summary.frames, 2)
        self.assertEqual(summary.source_images, 1)
        self.assertEqual(summary.total_detections, 3)
        self.assertEqual(summary.avg_infer_ms, 37.5)
        self.assertEqual(summary.detection_boxes_by_class, {"label": 1, "pillar": 2})
        self.assertEqual(summary.detection_frames_by_class, {"label": 1, "pillar": 2})
        self.assertEqual(summary.state_counts, {"approach_pillar": 1, "search_pillar": 1})
        self.assertEqual(summary.command_counts, {"st": 1})
        self.assertEqual(summary.bridge_attempts, {"hit": 0, "ocr": 1, "qr": 0})
        self.assertEqual({"ocr": 1}, {key: len(value) for key, value in summary.bridge_errors.items()})
        self.assertEqual(summary.first_state, "init")
        self.assertEqual(summary.final_state, "approach_pillar")
        self.assertEqual(len(summary.transitions), 2)

    def test_reads_jsonl_and_renders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "runtime.jsonl"
            records = [
                {
                    "frame": 3,
                    "infer_ms": 10,
                    "detections": [],
                    "safety": {"safe": False, "reason": "camera timeout", "command": "st"},
                    "bridge": {},
                    "state": None,
                }
            ]
            with path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")

            summary = summarize_runtime_log(path)
            rendered = render_runtime_summary(summary)

        self.assertEqual(summary.frames, 1)
        self.assertEqual(len(summary.unsafe_events), 1)
        self.assertIn("unsafe events: 1", rendered)
        self.assertIn("command counts: st=1", rendered)


if __name__ == "__main__":
    unittest.main()
