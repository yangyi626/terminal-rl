"""Reward shaping for executable terminal rollouts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .runner import CommandResult, TerminalSession


@dataclass(frozen=True)
class RewardConfig:
    """Weights for terminal task reward shaping."""

    success_reward: float = 1.0
    test_progress_max: float = 0.45
    test_command_bonus: float = 0.05
    inspect_bonus: float = 0.03
    edit_bonus: float = 0.05
    no_edit_penalty: float = 0.05
    no_action_penalty: float = 0.10
    invalid_action_penalty: float = 0.08
    timeout_penalty: float = 0.20
    failed_verifier_penalty: float = 0.05
    min_reward: float = -0.5
    max_reward: float = 1.0


@dataclass(frozen=True)
class RewardBreakdown:
    """Reward value plus diagnostic components."""

    score: float
    exact_success: bool
    reason: str
    components: dict[str, float]


def score_terminal_session(
    session: TerminalSession,
    *,
    invalid_actions: int = 0,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Score a completed terminal session from verifier and action traces."""
    cfg = config or RewardConfig()
    verifier = session.verifier_result
    action_results = session.action_results
    exact_success = bool(verifier and verifier.ok)
    if exact_success:
        return RewardBreakdown(
            score=cfg.success_reward,
            exact_success=True,
            reason="verifier_passed",
            components={"success": cfg.success_reward},
        )

    commands = [result.command for result in action_results if result.command]
    combined_output = "\n".join(
        [result.stdout + "\n" + result.stderr for result in action_results + ([verifier] if verifier else []) if result]
    )
    components: dict[str, float] = {}

    edited = any(_is_edit_command(command) for command in commands)
    progress = (_test_progress_reward(combined_output) * cfg.test_progress_max) if edited else 0.0
    if progress:
        components["test_progress"] = progress
    if any(_is_test_command(command) for command in commands):
        components["test_command"] = cfg.test_command_bonus
    if any(_is_inspect_command(command) for command in commands):
        components["inspect"] = cfg.inspect_bonus
    if edited:
        components["edit"] = cfg.edit_bonus
    elif commands:
        components["no_edit"] = -cfg.no_edit_penalty
    if not commands:
        components["no_action"] = -cfg.no_action_penalty
    if invalid_actions:
        components["invalid_action"] = -cfg.invalid_action_penalty * invalid_actions
    if any(result.timed_out for result in action_results) or (verifier and verifier.timed_out):
        components["timeout"] = -cfg.timeout_penalty
    if verifier is not None and not verifier.ok:
        components["failed_verifier"] = -cfg.failed_verifier_penalty

    score = _clamp(sum(components.values()), cfg.min_reward, cfg.max_reward)
    reason = ";".join(f"{key}={value:.3f}" for key, value in components.items()) or "no_signal"
    return RewardBreakdown(score=score, exact_success=False, reason=reason, components=components)


def _test_progress_reward(output: str) -> float:
    """Infer partial test progress from common test-runner output."""
    passed = 0
    failed = 0
    for match in re.finditer(r"(\d+)\s+passed", output, re.IGNORECASE):
        passed += int(match.group(1))
    for match in re.finditer(r"(\d+)\s+(?:failed|error|errors)", output, re.IGNORECASE):
        failed += int(match.group(1))
    if passed <= 0:
        return 0.0
    return passed / max(passed + failed, passed)


def _is_test_command(command: str) -> bool:
    return bool(re.search(r"\b(pytest|tox|npm\s+test|pnpm\s+test|yarn\s+test|make\s+test|go\s+test|cargo\s+test)\b", command))


def _is_inspect_command(command: str) -> bool:
    return bool(re.match(r"\s*(ls|cat|sed\s+-n|grep|rg|find|pwd|git\s+diff|git\s+status)\b", command))


def _is_edit_command(command: str) -> bool:
    return bool(
        re.search(
            r"(^|\s)(apply_patch|sed\s+-i|python3?\s+-\s+<<|perl\s+-i|cat\s+>|tee\s+|mv\s+|cp\s+|touch\s+)",
            command,
        )
    )


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))
