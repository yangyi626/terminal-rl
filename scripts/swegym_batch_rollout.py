#!/usr/bin/env python3
"""Run model-driven rollouts for a SWE-Gym executable task manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from swegym_model_rollout_smoke import chat_completion, format_observation

from terminal_rl.swegym_grpo.env import SYSTEM_PROMPT
from terminal_rl.swegym_grpo.protocol import parse_terminal_action
from terminal_rl.swegym_grpo.reward import score_terminal_session
from terminal_rl.swegym_grpo.runner import LocalTaskRunner
from terminal_rl.swegym_grpo.tasks import SwegymTask, load_tasks_jsonl


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:9001/v1")
    parser.add_argument("--model", default="swegym-openhands-sft")
    parser.add_argument("--workspace-root", default="/tmp/swegym-batch-rollout")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task-id", action="append", default=None)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tasks = load_tasks_jsonl(args.dataset)
    selected = set(args.task_id or [])
    if selected:
        tasks = [task for task in tasks if task.task_id in selected]
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit("no matching tasks")

    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    runner = LocalTaskRunner(args.workspace_root)
    summaries = []
    with output_path.open("w", encoding="utf-8") as writer:
        for index, task in enumerate(tasks, start=1):
            print(f"[{index}/{len(tasks)}] rollout {task.task_id}", flush=True)
            payload = rollout_task(
                task,
                runner=runner,
                base_url=args.base_url,
                model=args.model,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            writer.write(json.dumps(payload, ensure_ascii=False) + "\n")
            writer.flush()
            summaries.append(
                {
                    "task_id": task.task_id,
                    "reward": payload["reward"],
                    "success": payload["reward_exact_success"],
                    "verifier_exit_code": payload["verifier"]["exit_code"],
                    "turns": len(payload["turns"]),
                    "invalid_actions": payload["invalid_actions"],
                    "reward_reason": payload["reward_reason"],
                }
            )
            print(
                json.dumps(
                    summaries[-1],
                    ensure_ascii=False,
                ),
                flush=True,
            )

    rewards = [float(item["reward"]) for item in summaries]
    summary = {
        "dataset": args.dataset,
        "output": str(output_path),
        "task_count": len(summaries),
        "success_count": sum(1 for item in summaries if item["success"]),
        "mean_reward": sum(rewards) / len(rewards),
        "min_reward": min(rewards),
        "max_reward": max(rewards),
        "tasks": summaries,
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def rollout_task(
    task: SwegymTask,
    *,
    runner: LocalTaskRunner,
    base_url: str,
    model: str,
    max_turns: int,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    session = runner.start(task)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]
    invalid_actions = 0
    turns = []

    for turn_index in range(min(max_turns, task.max_turns)):
        assistant_text = chat_completion(
            base_url=base_url,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        messages.append({"role": "assistant", "content": assistant_text})
        action = parse_terminal_action(assistant_text)
        turn: dict[str, Any] = {
            "turn": turn_index,
            "assistant": assistant_text,
            "parsed_action": action.command,
            "parse_reason": action.reason,
            "finish": action.finish,
        }
        if action.finish:
            turns.append(turn)
            break
        if not action.command:
            invalid_actions += 1
            observation = "Observation: no valid shell command was found. Emit exactly one command."
            messages.append({"role": "user", "content": observation})
            turn["observation"] = observation
            turns.append(turn)
            continue
        result = runner.run(session, action.command, timeout_seconds=task.timeout_seconds)
        messages.append({"role": "user", "content": format_observation(result)})
        turn["result"] = result.__dict__
        turns.append(turn)
        if result.timed_out:
            break

    verifier = runner.verify(session)
    reward = score_terminal_session(session, invalid_actions=invalid_actions)
    return {
        "task_id": task.task_id,
        "workdir": str(session.workdir),
        "invalid_actions": invalid_actions,
        "verifier": verifier.__dict__,
        "reward": reward.score,
        "reward_exact_success": reward.exact_success,
        "reward_reason": reward.reason,
        "reward_components": reward.components,
        "turns": turns,
    }


if __name__ == "__main__":
    raise SystemExit(main())
