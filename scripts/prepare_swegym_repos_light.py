#!/usr/bin/env python3
"""Prepare SWE-Gym repo checkouts without full mirror caches."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task-id", action="append", default=None)
    parser.add_argument("--github-base-url", default="https://github.com")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    tasks = load_manifest(Path(args.manifest).expanduser())
    selected = set(args.task_id or [])
    prepared = 0
    for task in tasks:
        if selected and task["task_id"] not in selected:
            continue

        repo = task.get("metadata", {}).get("repo")
        base_commit = task.get("metadata", {}).get("base_commit")
        repo_path = Path(task["repo_path"]).expanduser()
        if not repo or not base_commit:
            raise ValueError(f"{task['task_id']}: metadata.repo and metadata.base_commit are required")

        if repo_path.exists() and args.skip_existing:
            prepared += 1
            continue

        source = f"{args.github_base_url.rstrip('/')}/{repo}.git"
        if not repo_path.exists():
            repo_path.parent.mkdir(parents=True, exist_ok=True)
            run(["git", "clone", "--filter=blob:none", source, str(repo_path)])

        ensure_commit(repo_path, str(base_commit))
        run(["git", "checkout", "--force", str(base_commit)], cwd=repo_path)
        run(["git", "clean", "-fdx"], cwd=repo_path)
        prepared += 1
        if args.limit and prepared >= args.limit:
            break

    print(json.dumps({"manifest": args.manifest, "prepared_count": prepared}, ensure_ascii=False, indent=2))
    return 0


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ensure_commit(repo_path: Path, commit: str) -> None:
    if run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_path, check=False).returncode == 0:
        return
    run(["git", "fetch", "--filter=blob:none", "origin", commit], cwd=repo_path, check=False)
    if run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_path, check=False).returncode == 0:
        return
    run(["git", "fetch", "--filter=blob:none", "--unshallow", "origin"], cwd=repo_path, check=False)
    if run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo_path, check=False).returncode == 0:
        return
    run(["git", "fetch", "--filter=blob:none", "--all", "--tags"], cwd=repo_path)


def run(command: list[str], *, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, cwd=cwd, check=check)


if __name__ == "__main__":
    raise SystemExit(main())
