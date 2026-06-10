"""Atropos environment for executable SWE-Gym style terminal tasks."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import Field

from .protocol import parse_terminal_action
from .reward import RewardConfig, score_terminal_session
from .runner import LocalTaskRunner
from .tasks import SwegymTask, load_tasks_jsonl

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a terminal coding agent. Work by issuing exactly one shell command per assistant turn.
Do not write hidden reasoning, role names, or simulated user/assistant messages.
Your whole assistant message should be either one shell command block or <final_answer>done</final_answer>.
Use this command format and stop immediately after the closing fence:
```bash
your command here
```
If you are unsure what to do first, run `ls -la` in that exact command format.
You have only a few turns. Use turn 1 to locate the relevant code, then make a minimal code edit with apply_patch, sed -i, tee, or a short python script.
After editing, run the relevant test command. Do not keep repeating directory listings after you have found the relevant file.
Stop with <final_answer>done</final_answer> only when the task is complete."""


class SwegymTerminalEnvConfig:  # replaced with BaseEnvConfig subclass at import time
    pass


def get_env_class():
    """Build the concrete Atropos env class lazily so reward utilities stay importable without Atropos."""
    from atroposlib.envs.base import BaseEnv, BaseEnvConfig, ScoredDataGroup
    from atroposlib.envs.server_handling.server_manager import APIServerConfig

    class _Config(BaseEnvConfig):
        dataset: str = Field(..., description="JSONL of executable SWE-Gym style tasks.")
        workspace_root: str = Field(
            default="/tmp/swegym-grpo-workspaces",
            description="Directory where per-rollout task workspaces are copied.",
        )
        system_prompt: str = Field(default=SYSTEM_PROMPT)
        max_turns: int = Field(default=20)
        max_generation_tokens: int = Field(default=1024)
        temperature: float = Field(default=0.8)
        top_p: float = Field(default=0.95)
        task_id: str | None = Field(default=None)
        save_trajectories_path: str | None = Field(default=None)
        reward_success: float = Field(default=1.0)
        reward_test_progress_max: float = Field(default=0.45)
        reward_no_action_penalty: float = Field(default=0.10)
        reward_no_edit_penalty: float = Field(default=0.05)
        reward_edit_bonus: float = Field(default=0.05)

    class SwegymTerminalEnv(BaseEnv):
        name = "swegym-terminal"
        env_config_cls = _Config

        def __init__(self, config: _Config, server_configs: list[APIServerConfig], slurm: bool = False, testing: bool = False):
            super().__init__(config, server_configs, slurm, testing)
            self.config = config
            self.tasks: list[SwegymTask] = []
            self.iter = 0
            self.runner = LocalTaskRunner(config.workspace_root)
            self._trajectory_writer = None
            if config.save_trajectories_path:
                path = Path(config.save_trajectories_path).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                self._trajectory_writer = path.open("a", encoding="utf-8")

        @classmethod
        def config_init(cls):
            config = _Config(dataset="data/swegym/train_exec.jsonl")
            return config, [
                APIServerConfig(
                    model_name=config.tokenizer_name,
                    base_url=config.rollout_server_url,
                    api_key="local",
                    server_type="openai",
                )
            ]

        async def setup(self) -> None:
            self.tasks = load_tasks_jsonl(self.config.dataset)
            if self.config.task_id:
                self.tasks = [task for task in self.tasks if task.task_id == self.config.task_id]
            if not self.tasks:
                raise ValueError("no SWE-Gym tasks available after filtering")
            logger.info("Loaded %d SWE-Gym terminal tasks", len(self.tasks))

        async def get_next_item(self) -> dict[str, Any]:
            if not self.tasks:
                await self.setup()
            task = self.tasks[self.iter % len(self.tasks)]
            self.iter += 1
            return task.__dict__

        async def evaluate(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def collect_trajectories(self, item: dict[str, Any]):
            task = SwegymTask.from_mapping(item)
            groups = []
            for sample_index in range(max(1, int(self.config.group_size))):
                messages, reward, node = await self._rollout_one(task, sample_index=sample_index)
                groups.append(
                    {
                        "tokens": node.tokens,
                        "masks": node.masked_tokens,
                        "inference_logprobs": node.logprobs,
                        "score": reward.score,
                        "messages": messages,
                        "reward_reason": reward.reason,
                    }
                )

            scored: ScoredDataGroup = {
                "tokens": [group["tokens"] for group in groups],
                "masks": [group["masks"] for group in groups],
                "scores": [group["score"] for group in groups],
                "advantages": None,
                "ref_logprobs": None,
                "messages": [group["messages"] for group in groups] if self.config.include_messages else None,
                "generation_params": None,
                "inference_logprobs": [group["inference_logprobs"] for group in groups],
                "group_overrides": {"task_id": task.task_id},
                "overrides": [{"reward_reason": group["reward_reason"]} for group in groups],
                "images": None,
                "distill_token_ids": [],
                "distill_logprobs": [],
            }
            return scored, []

        async def _rollout_one(self, task: SwegymTask, *, sample_index: int):
            async with self.server.managed_server(tokenizer=self.tokenizer) as managed:
                session = self.runner.start(task)
                messages: list[dict[str, str]] = [
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": task.prompt},
                ]
                invalid_actions = 0
                parse_reasons: list[str] = []
                max_turns = min(int(self.config.max_turns), int(task.max_turns))
                edited = False

                for _turn in range(max_turns):
                    completions = await managed.chat_completion(
                        messages=messages,
                        n=1,
                        max_tokens=int(self.config.max_generation_tokens),
                        temperature=float(self.config.temperature),
                        top_p=float(self.config.top_p),
                    )
                    raw_assistant_text = _strip_reasoning_from_text(_choice_text(completions.choices[0]))
                    action = parse_terminal_action(raw_assistant_text)
                    parse_reasons.append(action.reason)
                    if action.finish:
                        if not edited:
                            invalid_actions += 1
                            messages.append({"role": "assistant", "content": "<final_answer>done</final_answer>"})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "Observation: the task is not complete because no file was edited. "
                                        "Continue with exactly one shell command that makes a minimal code edit, "
                                        "then run the relevant test."
                                    ),
                                }
                            )
                            continue
                        messages.append({"role": "assistant", "content": "<final_answer>done</final_answer>"})
                        break
                    if not action.command:
                        invalid_actions += 1
                        messages.append({"role": "assistant", "content": raw_assistant_text})
                        messages.append({"role": "user", "content": "Observation: no valid shell command was found. Emit exactly one command."})
                        continue
                    if not edited and _turn >= 3 and _looks_like_inspect_command(action.command):
                        invalid_actions += 1
                        messages.append({"role": "assistant", "content": _format_command_message(action.command)})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "Observation: pure inspection commands are no longer allowed before an edit. "
                                    "Emit exactly one command that modifies the relevant code file, preferably with apply_patch."
                                ),
                            }
                        )
                        continue
                    messages.append({"role": "assistant", "content": _format_command_message(action.command)})
                    result = self.runner.run(session, action.command, timeout_seconds=task.timeout_seconds)
                    messages.append({"role": "user", "content": _format_observation(result.exit_code, result.stdout, result.stderr, result.timed_out)})
                    edited = edited or _looks_like_edit_command(action.command)
                    if result.timed_out:
                        break
                    turns_left = max_turns - _turn - 1
                    if not edited and turns_left in (1, 2):
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Observation: {turns_left} turns left. You have not edited files yet. "
                                    "The next command should make a minimal code edit, preferably with apply_patch, "
                                    "then use the remaining turn to run the relevant test."
                                ),
                            }
                        )

                state = managed.get_state()
                nodes = state.get("nodes") or []
                if not nodes:
                    raise RuntimeError(f"managed server produced no training nodes for task {task.task_id}")
                node = nodes[-1]

            verifier = self.runner.verify(session)
            messages.append(
                {
                    "role": "user",
                    "content": _format_observation(
                        verifier.exit_code,
                        verifier.stdout,
                        verifier.stderr,
                        verifier.timed_out,
                        prefix="Verifier",
                    ),
                }
            )
            reward = score_terminal_session(
                session,
                invalid_actions=invalid_actions,
                config=RewardConfig(
                    success_reward=float(self.config.reward_success),
                    test_progress_max=float(self.config.reward_test_progress_max),
                    no_action_penalty=float(self.config.reward_no_action_penalty),
                    no_edit_penalty=float(self.config.reward_no_edit_penalty),
                    edit_bonus=float(self.config.reward_edit_bonus),
                ),
            )
            self._write_trajectory(
                task,
                sample_index,
                messages,
                reward.score,
                reward.reason,
                parse_reasons=parse_reasons,
                invalid_actions=invalid_actions,
            )
            return messages, reward, node

        def _write_trajectory(
            self,
            task: SwegymTask,
            sample_index: int,
            messages: list[dict[str, str]],
            reward: float,
            reason: str,
            *,
            parse_reasons: list[str],
            invalid_actions: int,
        ) -> None:
            if self._trajectory_writer is None:
                return
            self._trajectory_writer.write(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "sample_index": sample_index,
                        "reward": reward,
                        "reward_reason": reason,
                        "parse_reasons": parse_reasons,
                        "invalid_actions": invalid_actions,
                        "messages": messages,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            self._trajectory_writer.flush()

    return SwegymTerminalEnv


def _choice_text(choice: Any) -> str:
    if hasattr(choice, "text") and choice.text is not None:
        return str(choice.text)
    message = getattr(choice, "message", None)
    if message is not None and hasattr(message, "content"):
        return str(message.content)
    return ""


def _strip_reasoning_from_text(text: str) -> str:
    if "</think>" in text:
        _, _, tail = text.partition("</think>")
        return tail.strip()
    if "<think>" in text:
        before, _, _ = text.partition("<think>")
        return before.strip()
    return text


def _format_command_message(command: str) -> str:
    return f"```bash\n{command.strip()}\n```"


def _format_observation(exit_code: int, stdout: str, stderr: str, timed_out: bool, *, prefix: str = "Observation") -> str:
    timeout = " timed_out=true" if timed_out else ""
    return f"{prefix}: exit_code={exit_code}{timeout}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"


def _looks_like_edit_command(command: str) -> bool:
    edit_markers = ("apply_patch", "sed -i", "tee ", "cat >", "python - <<", "python3 - <<", "perl -i")
    return any(marker in command for marker in edit_markers)


def _looks_like_inspect_command(command: str) -> bool:
    stripped = command.strip()
    inspect_prefixes = ("ls", "find", "grep", "rg", "cat", "pwd", "sed -n", "git status", "git diff")
    return any(stripped.startswith(prefix) for prefix in inspect_prefixes)


if __name__ == "__main__":
    get_env_class().cli()
