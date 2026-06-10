#!/usr/bin/env python3
"""Run a local reward smoke test for one SWE-Gym style task row."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from terminal_rl.swegym_grpo.protocol import parse_terminal_action
from terminal_rl.swegym_grpo.reward import score_terminal_session
from terminal_rl.swegym_grpo.runner import LocalTaskRunner
from terminal_rl.swegym_grpo.tasks import load_tasks_jsonl


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--workspace-root", default="/tmp/swegym-reward-smoke")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--command", required=True, help="Assistant text or shell command to execute as one action.")
    args = parser.parse_args()

    tasks = load_tasks_jsonl(args.dataset)
    if args.task_id:
        tasks = [task for task in tasks if task.task_id == args.task_id]
    if not tasks:
        raise SystemExit("no matching task")

    task = tasks[0]
    runner = LocalTaskRunner(args.workspace_root)
    session = runner.start(task)
    action = parse_terminal_action(args.command)
    invalid = 0
    if action.command:
        runner.run(session, action.command, timeout_seconds=task.timeout_seconds)
    else:
        invalid = 1
    runner.verify(session)
    reward = score_terminal_session(session, invalid_actions=invalid)
    print(
        json.dumps(
            {
                "task_id": task.task_id,
                "parsed_action": action.command,
                "action_reason": action.reason,
                "verifier_exit_code": session.verifier_result.exit_code if session.verifier_result else None,
                "reward": reward.score,
                "reward_reason": reward.reason,
                "workdir": str(session.workdir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

