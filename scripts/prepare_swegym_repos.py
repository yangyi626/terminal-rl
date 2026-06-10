#!/usr/bin/env python3
"""Prepare per-instance repository checkouts for SWE-Gym executable tasks."""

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
    parser.add_argument("--cache-root", default=None, help="Optional bare clone cache root, one cache per GitHub repo.")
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
        if not repo_path.exists():
            repo_path.parent.mkdir(parents=True, exist_ok=True)
            source = f"{args.github_base_url.rstrip('/')}/{repo}.git"
            if args.cache_root:
                source = str(ensure_repo_cache(repo, source, Path(args.cache_root).expanduser()))
            run(["git", "clone", source, str(repo_path)])
        run(["git", "fetch", "--all", "--tags"], cwd=repo_path)
        run(["git", "checkout", "--force", str(base_commit)], cwd=repo_path)
        run(["git", "clean", "-fdx"], cwd=repo_path)
        prepared += 1
        if args.limit and prepared >= args.limit:
            break

    print(json.dumps({"manifest": args.manifest, "prepared_count": prepared}, ensure_ascii=False, indent=2))
    return 0


def load_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ensure_repo_cache(repo: str, source_url: str, cache_root: Path) -> Path:
    cache_path = cache_root / f"{repo.replace('/', '__')}.git"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        run(["git", "fetch", "--all", "--tags"], cwd=cache_path)
    else:
        run(["git", "clone", "--mirror", source_url, str(cache_path)])
    return cache_path


def run(command: list[str], *, cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
