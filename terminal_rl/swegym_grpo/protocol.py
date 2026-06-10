"""Text command protocol parsing for terminal-agent rollouts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


_FENCED_BLOCK_RE = re.compile(r"```(?:bash|sh|shell|console)?\s*\n(?P<body>.*?)```", re.DOTALL | re.IGNORECASE)
_XML_COMMAND_RE = re.compile(
    r"<(?:execute_bash|command|bash|shell)>\s*(?P<body>.*?)\s*</(?:execute_bash|command|bash|shell)>",
    re.DOTALL | re.IGNORECASE,
)
_LABELED_COMMAND_RE = re.compile(r"^(?:command|cmd|shell|bash)\s*:\s*(?P<body>.+)$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class ParsedAction:
    """A model action extracted from assistant text."""

    command: str | None
    finish: bool = False
    raw: str = ""
    reason: str = ""


def parse_terminal_action(text: str) -> ParsedAction:
    """Extract one shell command from an assistant response.

    The parser accepts the common formats seen in agent SFT data:
    fenced bash blocks, XML-ish tags, JSON objects with `cmd`/`command`,
    and labeled `COMMAND:` lines. `final`/`finish` markers terminate a rollout.
    """
    raw = text or ""
    lowered = raw.lower()
    if "<final_answer>" in lowered or "<finish>" in lowered or "final answer:" in lowered:
        return ParsedAction(command=None, finish=True, raw=raw, reason="finish_marker")

    command = _from_json(raw)
    if command:
        return ParsedAction(command=command, raw=raw, reason="json")

    for regex, reason in ((_XML_COMMAND_RE, "xml"), (_FENCED_BLOCK_RE, "fenced"), (_LABELED_COMMAND_RE, "labeled")):
        match = regex.search(raw)
        if match:
            command = _clean_command(match.group("body"))
            if command:
                return ParsedAction(command=command, raw=raw, reason=reason)

    stripped = raw.strip()
    if _looks_like_single_shell_command(stripped):
        return ParsedAction(command=stripped, raw=raw, reason="bare")

    return ParsedAction(command=None, raw=raw, reason="unparseable")


def _from_json(text: str) -> str | None:
    stripped = text.strip()
    candidates = [stripped]
    fenced = re.search(r"```(?:json)?\s*\n(?P<body>.*?)```", stripped, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.insert(0, fenced.group("body").strip())
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            for key in ("cmd", "command", "shell", "bash"):
                value = payload.get(key)
                if isinstance(value, str):
                    cleaned = _clean_command(value)
                    if cleaned:
                        return cleaned
    return None


def _clean_command(command: str) -> str:
    lines = [line.rstrip() for line in command.strip().splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines).strip()


def _looks_like_single_shell_command(text: str) -> bool:
    if not text:
        return False
    first = text.strip().split(maxsplit=1)[0]
    common = {
        "ls",
        "cat",
        "sed",
        "grep",
        "rg",
        "find",
        "python",
        "python3",
        "pytest",
        "npm",
        "pip",
        "git",
        "bash",
        "sh",
        "make",
        "mv",
        "cp",
        "mkdir",
        "rm",
        "touch",
    }
    return first in common or text.startswith("./")
