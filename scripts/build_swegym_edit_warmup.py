#!/usr/bin/env python3
"""Build a tiny SWE-Gym edit-action warmup dataset for LlamaFactory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from terminal_rl.swegym_grpo.env import SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True, help="Executable SWE-Gym JSONL task file.")
    parser.add_argument("--swegym-parquet", required=True, help="SWE-Gym parquet with gold patches.")
    parser.add_argument("--output", required=True, help="Output OpenAI-format JSONL.")
    parser.add_argument("--variants", type=int, default=1, help="Number of trajectory variants per task.")
    args = parser.parse_args()

    tasks = {}
    with Path(args.tasks).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                tasks[row["task_id"]] = row

    df = pd.read_parquet(args.swegym_parquet)
    patch_by_id = {
        str(row.instance_id): str(row.patch)
        for row in df.itertuples(index=False)
        if str(row.instance_id) in tasks and str(row.patch).strip()
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for task_id in sorted(tasks):
            patch = patch_by_id.get(task_id)
            if not patch:
                continue
            task = tasks[task_id]
            for messages in build_message_variants(task, patch, max(1, args.variants)):
                f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")


def build_message_variants(task: dict, patch: str, variants: int) -> list[list[dict[str, str]]]:
    changed_files = _changed_files(patch)
    first_file = changed_files[0] if changed_files else "."
    test_cmd = _focused_test_command(task)

    locate_cmd = _locate_command(changed_files, task["prompt"])
    inspect_cmd = f"sed -n '1,220p' {first_file}"
    grep_cmd = _grep_command(changed_files, task["prompt"])
    apply_cmd = _patch_command(patch)

    plans = [
        [
            (locate_cmd, "Observation: found the relevant source file and nearby tests. Next inspect the implementation before editing."),
            (inspect_cmd, "Observation: the implementation area is visible. Apply a minimal source patch now."),
            (apply_cmd, "Observation: patch applied cleanly. Run the focused verifier command."),
            (test_cmd, "Observation: focused verifier passed. The task is complete."),
        ],
        [
            (locate_cmd, "Observation: found the likely file. You have enough information; apply the minimal source patch now."),
            (apply_cmd, "Observation: patch applied cleanly. Run the focused verifier command."),
            (test_cmd, "Observation: focused verifier passed. The task is complete."),
        ],
        [
            (grep_cmd, "Observation: the relevant symbol and target file are identified. Apply the source patch now."),
            (apply_cmd, "Observation: patch applied cleanly. Run the focused verifier command."),
            (test_cmd, "Observation: focused verifier passed. The task is complete."),
        ],
        [
            (inspect_cmd, "Observation: target implementation is visible. Apply the fix now; do not run more search commands."),
            (apply_cmd, "Observation: patch applied cleanly. Run the focused verifier command."),
            (test_cmd, "Observation: focused verifier passed. The task is complete."),
        ],
    ]

    return [_messages_from_plan(task["prompt"], plan) for plan in plans[:variants]]


def _messages_from_plan(prompt: str, plan: list[tuple[str, str]]) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for command, observation in plan:
        messages.append({"role": "assistant", "content": _bash(command)})
        messages.append({"role": "user", "content": observation})
    messages.append({"role": "assistant", "content": "<final_answer>done</final_answer>"})
    return messages


def _changed_files(patch: str) -> list[str]:
    files: list[str] = []
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                path = parts[3]
                if path.startswith("b/"):
                    path = path[2:]
                files.append(path)
    return files


def _locate_command(changed_files: list[str], prompt: str) -> str:
    if changed_files:
        dirs = sorted({Path(path).parts[0] for path in changed_files if Path(path).parts})
        return " && ".join(f"find {directory} -maxdepth 4 -type f | head -50" for directory in dirs)
    if "dynamodb" in prompt.lower():
        return "find moto/dynamodb tests/test_dynamodb -type f | head -80"
    if "lambda" in prompt.lower():
        return "find moto/awslambda tests/test_awslambda -type f | head -80"
    return "find moto tests -type f | head -80"


def _grep_command(changed_files: list[str], prompt: str) -> str:
    roots = _search_roots(changed_files, prompt)
    words = _keywords(prompt)
    pattern = "\\|".join(words[:4]) if words else "TODO"
    return f"grep -Rni \"{pattern}\" {' '.join(roots)} --include='*.py' | head -40"


def _search_roots(changed_files: list[str], prompt: str) -> list[str]:
    if changed_files:
        return sorted({Path(path).parts[0] for path in changed_files if Path(path).parts})
    lowered = prompt.lower()
    if "dynamodb" in lowered:
        return ["moto/dynamodb", "tests/test_dynamodb"]
    if "lambda" in lowered:
        return ["moto/awslambda", "tests/test_awslambda"]
    return ["moto", "tests"]


def _keywords(prompt: str) -> list[str]:
    words: list[str] = []
    for raw in prompt.replace("`", " ").replace("_", " ").split():
        word = "".join(ch for ch in raw if ch.isalnum())
        if len(word) >= 5 and word.lower() not in {"using", "created", "function", "failed", "because"}:
            lowered = word.lower()
            if lowered not in words:
                words.append(lowered)
    return words


def _focused_test_command(task: dict) -> str:
    metadata = task.get("metadata") or {}
    fail_to_pass = metadata.get("fail_to_pass") or metadata.get("FAIL_TO_PASS")
    if isinstance(fail_to_pass, list) and fail_to_pass:
        quoted = " ".join(_shell_quote(str(test)) for test in fail_to_pass)
        return f"python -m pytest -q {quoted}"
    return task.get("verifier_cmd") or task.get("test_cmd") or "python -m pytest -q"


def _shell_quote(value: str) -> str:
    if all(ch.isalnum() or ch in "/._:-" for ch in value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _patch_command(patch: str) -> str:
    return (
        "python - <<'PY'\n"
        "import subprocess\n"
        "patch = r'''\n"
        f"{patch.rstrip()}\n"
        "'''\n"
        "subprocess.run(['git', 'apply'], input=patch, text=True, check=True)\n"
        "PY"
    )


def _bash(command: str) -> str:
    return f"```bash\n{command.strip()}\n```"


if __name__ == "__main__":
    main()
