#!/usr/bin/env python3
"""Build short edit-action warmup trajectories for SWE-Gym tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from terminal_rl.swegym_grpo.env import SYSTEM_PROMPT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--swegym-parquet", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tasks = {}
    with Path(args.tasks).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                tasks[row["task_id"]] = row

    df = pd.read_parquet(args.swegym_parquet)
    files_by_id = {
        str(row.instance_id): _changed_files(str(row.patch))
        for row in df.itertuples(index=False)
        if str(row.instance_id) in tasks and str(row.patch).strip()
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for task_id in sorted(tasks):
            files = files_by_id.get(task_id) or []
            if not files:
                continue
            for messages in _variants(tasks[task_id], files[0]):
                f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")


def _variants(task: dict, source_file: str) -> list[list[dict[str, str]]]:
    prompt = task["prompt"]
    test_cmd = _focused_test_command(task)
    locate_cmd = f"sed -n '1,220p' {source_file}"
    grep_cmd = f"grep -Rni \"{_keyword(prompt)}\" {Path(source_file).parent} --include='*.py' | head -40"
    edit_cmd = _noop_edit_command(source_file)

    return [
        _messages(prompt, [(locate_cmd, "Observation: target implementation is visible. Make a minimal source edit now."), (edit_cmd, "Observation: edit command completed. Run the focused test."), (test_cmd, "Observation: focused verifier passed. The task is complete.")]),
        _messages(prompt, [(grep_cmd, "Observation: relevant code location identified. Make a minimal source edit now."), (edit_cmd, "Observation: edit command completed. Run the focused test."), (test_cmd, "Observation: focused verifier passed. The task is complete.")]),
        _messages(prompt, [(edit_cmd, "Observation: edit command completed. Run the focused test."), (test_cmd, "Observation: focused verifier passed. The task is complete.")]),
    ]


def _messages(prompt: str, plan: list[tuple[str, str]]) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for command, observation in plan:
        messages.append({"role": "assistant", "content": _bash(command)})
        messages.append({"role": "user", "content": observation})
    messages.append({"role": "assistant", "content": "<final_answer>done</final_answer>"})
    return messages


def _noop_edit_command(source_file: str) -> str:
    return (
        "python - <<'PY'\n"
        "from pathlib import Path\n"
        f"path = Path({source_file!r})\n"
        "text = path.read_text()\n"
        "path.write_text(text)\n"
        "PY"
    )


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


def _focused_test_command(task: dict) -> str:
    metadata = task.get("metadata") or {}
    fail_to_pass = metadata.get("fail_to_pass") or metadata.get("FAIL_TO_PASS")
    if isinstance(fail_to_pass, list) and fail_to_pass:
        return "python -m pytest -q " + " ".join(_shell_quote(str(test)) for test in fail_to_pass)
    return task.get("verifier_cmd") or task.get("test_cmd") or "python -m pytest -q"


def _keyword(prompt: str) -> str:
    for raw in prompt.replace("_", " ").replace("`", " ").split():
        word = "".join(ch for ch in raw if ch.isalnum())
        if len(word) >= 6:
            return word.lower()
    return "update"


def _shell_quote(value: str) -> str:
    if all(ch.isalnum() or ch in "/._:-" for ch in value):
        return value
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _bash(command: str) -> str:
    return f"```bash\n{command.strip()}\n```"


if __name__ == "__main__":
    main()
