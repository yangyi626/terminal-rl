from pathlib import Path

from terminal_rl.swegym_grpo.protocol import parse_terminal_action
from terminal_rl.swegym_grpo.reward import score_terminal_session
from terminal_rl.swegym_grpo.runner import LocalTaskRunner
from terminal_rl.swegym_grpo.tasks import SwegymTask


def test_parse_terminal_action_fenced_bash():
    action = parse_terminal_action("Let's inspect.\n```bash\npytest -q\n```")

    assert action.command == "pytest -q"
    assert action.reason == "fenced"


def test_runner_and_reward_success(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "math_utils.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "test_math_utils.py").write_text(
        "from math_utils import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    task = SwegymTask(
        task_id="toy",
        prompt="Fix add.",
        repo_path=str(repo),
        verifier_cmd="pytest -q",
        timeout_seconds=30,
    )
    runner = LocalTaskRunner(tmp_path / "work")
    session = runner.start(task)

    runner.run(session, "python - <<'PY'\nfrom pathlib import Path\np=Path('math_utils.py')\np.write_text('def add(a, b):\\n    return a + b\\n')\nPY")
    runner.verify(session)
    reward = score_terminal_session(session)

    assert session.verifier_result is not None
    assert session.verifier_result.ok
    assert reward.score == 1.0
    assert reward.exact_success


def test_reward_penalizes_no_action(tmp_path):
    task = SwegymTask(task_id="empty", prompt="Do it.", verifier_cmd="false")
    runner = LocalTaskRunner(tmp_path / "work")
    session = runner.start(task)
    runner.verify(session)
    reward = score_terminal_session(session, invalid_actions=1)

    assert reward.score < 0
    assert "no_action" in reward.components


def test_setup_commands_do_not_count_as_actions(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    task = SwegymTask(
        task_id="setup-only",
        prompt="Do it.",
        repo_path=str(repo),
        setup_cmd="touch setup-ran",
        verifier_cmd="test -f setup-ran && false",
    )
    runner = LocalTaskRunner(tmp_path / "work")
    session = runner.start(task)

    assert len(session.setup_results) == 1
    assert session.setup_results[0].ok
    assert session.action_results == []

    runner.verify(session)
    reward = score_terminal_session(session)

    assert "no_action" in reward.components


def test_test_progress_requires_model_edit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    task = SwegymTask(task_id="inspect-only", prompt="Do it.", repo_path=str(repo), verifier_cmd="false")
    runner = LocalTaskRunner(tmp_path / "work")
    session = runner.start(task)

    runner.run(session, "ls -la")
    session.verifier_result = session.action_results[-1].__class__(
        command="pytest -q",
        exit_code=1,
        stdout="9 passed, 1 failed",
        stderr="",
    )
    reward = score_terminal_session(session)

    assert "test_progress" not in reward.components
    assert "no_edit" in reward.components


def test_test_progress_counts_after_model_edit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    task = SwegymTask(task_id="edited", prompt="Do it.", repo_path=str(repo), verifier_cmd="false")
    runner = LocalTaskRunner(tmp_path / "work")
    session = runner.start(task)

    runner.run(session, "python - <<'PY'\nfrom pathlib import Path\nPath('x.txt').write_text('x')\nPY")
    session.verifier_result = session.action_results[-1].__class__(
        command="pytest -q",
        exit_code=1,
        stdout="9 passed, 1 failed",
        stderr="",
    )
    reward = score_terminal_session(session)

    assert "edit" in reward.components
    assert "test_progress" in reward.components
