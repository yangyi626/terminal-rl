"""Local terminal sandbox runner for SWE-Gym style tasks."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .tasks import CommandSpec, SwegymTask


@dataclass(frozen=True)
class CommandResult:
    """Result of a shell command executed in a task workspace."""

    command: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


@dataclass
class TerminalSession:
    """Mutable local task session."""

    task: SwegymTask
    workdir: Path
    setup_results: list[CommandResult] = field(default_factory=list)
    action_results: list[CommandResult] = field(default_factory=list)
    verifier_result: CommandResult | None = None


class LocalTaskRunner:
    """Create task workspaces and run commands with timeouts."""

    def __init__(self, workspace_root: str | Path, *, output_limit_chars: int = 12000):
        self.workspace_root = Path(workspace_root).expanduser()
        self.output_limit_chars = output_limit_chars
        self.workspace_root.mkdir(parents=True, exist_ok=True)

    def start(self, task: SwegymTask) -> TerminalSession:
        workdir = self.workspace_root / f"{task.task_id}-{uuid.uuid4().hex[:8]}"
        if task.repo_path:
            source = Path(task.repo_path).expanduser()
            if not source.exists():
                raise FileNotFoundError(f"repo_path not found for {task.task_id}: {source}")
            shutil.copytree(source, workdir, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
        else:
            workdir.mkdir(parents=True, exist_ok=False)

        session = TerminalSession(task=task, workdir=workdir)
        for command in _flatten_commands(task.setup_cmd):
            session.setup_results.append(
                self.run(
                    session,
                    command,
                    timeout_seconds=task.timeout_seconds,
                    record_action=False,
                )
            )
        return session

    def run(
        self,
        session: TerminalSession,
        command: str,
        *,
        timeout_seconds: int | None = None,
        record_action: bool = True,
    ) -> CommandResult:
        timeout = timeout_seconds or session.task.timeout_seconds
        try:
            proc = subprocess.run(
                command,
                cwd=session.workdir,
                shell=True,
                text=True,
                capture_output=True,
                timeout=timeout,
            )
            result = CommandResult(
                command=command,
                exit_code=int(proc.returncode),
                stdout=_truncate(proc.stdout, self.output_limit_chars),
                stderr=_truncate(proc.stderr, self.output_limit_chars),
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            result = CommandResult(
                command=command,
                exit_code=124,
                stdout=_truncate(exc.stdout or "", self.output_limit_chars),
                stderr=_truncate(exc.stderr or f"Command timed out after {timeout}s", self.output_limit_chars),
                timed_out=True,
            )
        if record_action:
            session.action_results.append(result)
        return result

    def verify(self, session: TerminalSession) -> CommandResult:
        command = session.task.verifier_cmd or session.task.test_cmd
        commands = _flatten_commands(command)
        if not commands:
            result = CommandResult(
                command="",
                exit_code=2,
                stdout="",
                stderr="No verifier_cmd or test_cmd configured for task.",
                timed_out=False,
            )
            session.verifier_result = result
            return result

        last: CommandResult | None = None
        for command_item in commands:
            last = self.run(
                session,
                command_item,
                timeout_seconds=session.task.timeout_seconds,
                record_action=False,
            )
            if not last.ok:
                break
        session.verifier_result = last
        return last


def _flatten_commands(command: CommandSpec | None) -> list[str]:
    if command is None:
        return []
    if isinstance(command, str):
        return [command]
    return list(command)


def _truncate(text: str | bytes, limit: int) -> str:
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    if len(text) <= limit:
        return text
    half = max(1, limit // 2)
    return text[:half] + "\n...[truncated]...\n" + text[-half:]
