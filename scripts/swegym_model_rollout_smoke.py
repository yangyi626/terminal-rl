#!/usr/bin/env python3
"""Run one model-driven SWE-Gym terminal rollout against an OpenAI-compatible server."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from terminal_rl.swegym_grpo.env import SYSTEM_PROMPT
from terminal_rl.swegym_grpo.protocol import parse_terminal_action
from terminal_rl.swegym_grpo.reward import score_terminal_session
from terminal_rl.swegym_grpo.runner import CommandResult, LocalTaskRunner
from terminal_rl.swegym_grpo.tasks import load_tasks_jsonl


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:9001/v1")
    parser.add_argument("--model", default="swegym-openhands-sft")
    parser.add_argument("--workspace-root", default="/tmp/swegym-model-rollout-smoke")
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    tasks = load_tasks_jsonl(args.dataset)
    if args.task_id:
        tasks = [task for task in tasks if task.task_id == args.task_id]
    if not tasks:
        raise SystemExit("no matching task")

    task = tasks[0]
    runner = LocalTaskRunner(args.workspace_root)
    session = runner.start(task)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]
    invalid_actions = 0
    turns = []

    for turn_index in range(min(args.max_turns, task.max_turns)):
        assistant_text = chat_completion(
            base_url=args.base_url,
            model=args.model,
            messages=messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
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
        observation = format_observation(result)
        messages.append({"role": "user", "content": observation})
        turn["result"] = result.__dict__
        turns.append(turn)
        if result.timed_out:
            break

    verifier = runner.verify(session)
    reward = score_terminal_session(session, invalid_actions=invalid_actions)
    payload = {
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
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if verifier.ok else 2


def chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    last_error = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                payload = json.loads(response.read().decode())
            return str(payload["choices"][0]["message"]["content"])
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(1)
    raise RuntimeError(f"chat completion failed: {last_error}")


def format_observation(result: CommandResult) -> str:
    timeout = " timed_out=true" if result.timed_out else ""
    return f"Observation: exit_code={result.exit_code}{timeout}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


if __name__ == "__main__":
    raise SystemExit(main())

