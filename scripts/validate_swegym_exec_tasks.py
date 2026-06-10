#!/usr/bin/env python3
"""Validate SWE-Gym executable task JSONL manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from terminal_rl.swegym_grpo.tasks import load_tasks_jsonl


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--check-repos", action="store_true")
    parser.add_argument("--check-verifier", action="store_true")
    args = parser.parse_args()

    tasks = load_tasks_jsonl(args.dataset)
    missing_repos = []
    missing_verifier = []
    for task in tasks:
        if args.check_repos and task.repo_path and not Path(task.repo_path).expanduser().exists():
            missing_repos.append({"task_id": task.task_id, "repo_path": task.repo_path})
        if args.check_verifier and not (task.verifier_cmd or task.test_cmd):
            missing_verifier.append(task.task_id)

    payload = {
        "dataset": str(Path(args.dataset).expanduser()),
        "task_count": len(tasks),
        "first_task": {
            "task_id": tasks[0].task_id,
            "repo_path": tasks[0].repo_path,
            "test_cmd": tasks[0].test_cmd,
            "verifier_cmd": tasks[0].verifier_cmd,
            "timeout_seconds": tasks[0].timeout_seconds,
            "max_turns": tasks[0].max_turns,
        },
        "missing_repo_count": len(missing_repos),
        "missing_repos": missing_repos[:20],
        "missing_verifier_count": len(missing_verifier),
        "missing_verifier_task_ids": missing_verifier[:20],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if missing_repos or missing_verifier else 0


if __name__ == "__main__":
    raise SystemExit(main())

