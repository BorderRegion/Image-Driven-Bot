#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from combat_robot.task.scenario_runner import (
    built_in_scenario,
    built_in_scenarios,
    render_scenario_run,
    run_state_scenario,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="all", choices=["all", *sorted(built_in_scenarios())])
    parser.add_argument("--json", action="store_true", help="print machine-readable scenario result")
    args = parser.parse_args()

    names = sorted(built_in_scenarios()) if args.scenario == "all" else [args.scenario]
    runs = [run_state_scenario(name, built_in_scenario(name)) for name in names]

    if args.json:
        print(json.dumps([run.to_dict() for run in runs], ensure_ascii=False, indent=2))
        return 0

    for index, run in enumerate(runs):
        if index:
            print()
        print(render_scenario_run(run))
    print("\nstate scenario dry-run passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
