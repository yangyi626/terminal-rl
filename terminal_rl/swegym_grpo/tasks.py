"""Task schema for SWE-Gym style terminal RL."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CommandSpec = str | list[str]


@dataclass(frozen=True)
class SwegymTask:
    """One executable terminal task."""

    task_id: str
    prompt: str
    repo_path: str | None = None
    setup_cmd: CommandSpec | None = None
    test_cmd: CommandSpec | None = None
    verifier_cmd: CommandSpec | None = None
    timeout_seconds: int = 60
    max_turns: int = 20
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, row: dict[str, Any], *, base_dir: Path | None = None) -> "SwegymTask":
        task_id = str(row.get("task_id") or row.get("id") or "").strip()
        prompt = str(row.get("prompt") or row.get("instruction") or row.get("problem_statement") or "").strip()
        if not task_id or not prompt:
            raise ValueError("each task row must contain `task_id`/`id` and `prompt`/`instruction`")

        repo_path = row.get("repo_path") or row.get("workspace") or row.get("repo")
        if isinstance(repo_path, str) and base_dir is not None:
            candidate = Path(repo_path)
            if not candidate.is_absolute():
                repo_path = str((base_dir / candidate).resolve())

        metadata = dict(row.get("metadata") or {})
        for key, value in row.items():
            if key not in {
                "task_id",
                "id",
                "prompt",
                "instruction",
                "problem_statement",
                "repo_path",
                "workspace",
                "repo",
                "setup_cmd",
                "test_cmd",
                "verifier_cmd",
                "timeout_seconds",
                "max_turns",
                "metadata",
            }:
                metadata.setdefault(key, value)

        return cls(
            task_id=task_id,
            prompt=prompt,
            repo_path=str(repo_path) if repo_path else None,
            setup_cmd=_command_or_none(row.get("setup_cmd")),
            test_cmd=_command_or_none(row.get("test_cmd")),
            verifier_cmd=_command_or_none(row.get("verifier_cmd")),
            timeout_seconds=int(row.get("timeout_seconds") or 60),
            max_turns=int(row.get("max_turns") or 20),
            metadata=metadata,
        )


def load_tasks_jsonl(path: str | Path) -> list[SwegymTask]:
    """Load tasks from a JSONL file."""
    dataset_path = Path(path).expanduser()
    if not dataset_path.exists():
        raise FileNotFoundError(f"task dataset not found: {dataset_path}")
    tasks: list[SwegymTask] = []
    for line_number, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise TypeError(f"{dataset_path}:{line_number}: row must be a JSON object")
        try:
            tasks.append(SwegymTask.from_mapping(row, base_dir=dataset_path.parent))
        except Exception as exc:
            raise ValueError(f"{dataset_path}:{line_number}: invalid task row: {exc}") from exc
    if not tasks:
        raise ValueError(f"task dataset is empty: {dataset_path}")
    return tasks


def _command_or_none(value: Any) -> CommandSpec | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise TypeError("command fields must be strings or lists of strings")

