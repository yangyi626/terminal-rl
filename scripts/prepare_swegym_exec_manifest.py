#!/usr/bin/env python3
"""Convert SWE-Gym/SWE-Bench style metadata into executable task JSONL."""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="SWE-Gym parquet/json/jsonl metadata file.")
    parser.add_argument("--output", required=True, help="Output executable task JSONL.")
    parser.add_argument("--repo-root", required=True, help="Root containing per-task repository checkouts.")
    parser.add_argument(
        "--repo-path-template",
        default="{repo_root}/{instance_id}",
        help="Template with {repo_root}, {repo}, {repo_slug}, {instance_id}. Default expects one checkout per task.",
    )
    parser.add_argument("--patch-dir", default=None, help="Where to write verifier test patches.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument(
        "--setup-cmd",
        action="append",
        default=[],
        help="Extra setup command inserted before applying test_patch. Repeatable.",
    )
    parser.add_argument("--include-pass-to-pass", action="store_true", help="Also run PASS_TO_PASS regression tests.")
    parser.add_argument("--repo", action="append", default=None, help="Only include this repo, e.g. getmoto/moto. Repeatable.")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser()
    output_path = Path(args.output).expanduser()
    repo_root = Path(args.repo_root).expanduser().resolve()
    patch_dir = Path(args.patch_dir).expanduser() if args.patch_dir else output_path.parent / "test_patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = load_rows(input_path)
    allow_repos = set(args.repo or [])
    written = 0
    with output_path.open("w", encoding="utf-8") as writer:
        for row in rows:
            repo = str(row.get("repo") or "").strip()
            if allow_repos and repo not in allow_repos:
                continue
            task = build_task(
                row,
                repo_root=repo_root,
                repo_path_template=args.repo_path_template,
                patch_dir=patch_dir,
                timeout_seconds=args.timeout_seconds,
                max_turns=args.max_turns,
                include_pass_to_pass=args.include_pass_to_pass,
                extra_setup_cmds=args.setup_cmd,
            )
            writer.write(json.dumps(task, ensure_ascii=False) + "\n")
            written += 1
            if args.limit and written >= args.limit:
                break

    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "patch_dir": str(patch_dir),
                "task_count": written,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        return [normalize_mapping(row) for row in df.to_dict(orient="records")]
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [normalize_mapping(row) for row in payload]
        raise TypeError("JSON input must be a list of objects")
    raise ValueError(f"unsupported input format: {path}")


def build_task(
    row: dict[str, Any],
    *,
    repo_root: Path,
    repo_path_template: str,
    patch_dir: Path,
    timeout_seconds: int,
    max_turns: int,
    include_pass_to_pass: bool,
    extra_setup_cmds: list[str],
) -> dict[str, Any]:
    instance_id = required_str(row, "instance_id")
    repo = required_str(row, "repo")
    base_commit = required_str(row, "base_commit")
    repo_slug = repo.replace("/", "__")
    repo_path = repo_path_template.format(
        repo_root=str(repo_root),
        repo=repo,
        repo_slug=repo_slug,
        instance_id=instance_id,
    )

    test_patch = str(row.get("test_patch") or "")
    patch_path: Path | None = None
    setup_cmd: list[str] = [command for command in extra_setup_cmds if command.strip()]
    if test_patch.strip():
        patch_path = patch_dir / f"{safe_filename(instance_id)}.test.patch"
        patch_path.write_text(test_patch, encoding="utf-8")
        setup_cmd.append(f"git apply --whitespace=nowarn {shlex.quote(str(patch_path.resolve()))}")

    fail_to_pass = as_str_list(row.get("FAIL_TO_PASS"))
    pass_to_pass = as_str_list(row.get("PASS_TO_PASS"))
    tests = list(fail_to_pass)
    if include_pass_to_pass:
        tests.extend(pass_to_pass)
    if not tests:
        tests = pass_to_pass
    verifier_cmd = "python -m pytest -q " + " ".join(shlex.quote(test) for test in tests) if tests else "python -m pytest -q"

    prompt = (
        str(row.get("problem_statement") or "").strip()
        + "\n\n"
        + "You are in the repository root. Modify the code to solve the issue, then run the relevant tests."
    ).strip()

    return {
        "task_id": instance_id,
        "prompt": prompt,
        "repo_path": repo_path,
        "setup_cmd": setup_cmd,
        "verifier_cmd": verifier_cmd,
        "timeout_seconds": timeout_seconds,
        "max_turns": max_turns,
        "metadata": {
            "repo": repo,
            "base_commit": base_commit,
            "version": scalar(row.get("version")),
            "fail_to_pass": fail_to_pass,
            "pass_to_pass": pass_to_pass,
            "test_patch_path": str(patch_path.resolve()) if patch_path else None,
        },
    }


def normalize_mapping(row: dict[str, Any]) -> dict[str, Any]:
    return {key: scalar(value) for key, value in row.items()}


def scalar(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def required_str(row: dict[str, Any], key: str) -> str:
    value = str(row.get(key) or "").strip()
    if not value:
        raise ValueError(f"missing required field: {key}")
    return value


def as_str_list(value: Any) -> list[str]:
    value = scalar(value)
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    return []


def safe_filename(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)


if __name__ == "__main__":
    raise SystemExit(main())
