"""Level 10 (Capstone): Run the agent end to end.

These tests run the scripted demo — a real agent run over real subprocesses,
with only the model's responses pre-scripted. They exercise Levels 1-5 and 8
together, so finish those first.
"""

import json
import shutil
import subprocess

import pytest

from nano_swe_agent.demo import run_demo
from nano_swe_agent.run import main


@pytest.fixture(scope="module")
def demo_result():
    """Run the demo once for all tests in this module."""
    result = run_demo(print_messages=False)
    yield result
    shutil.rmtree(result["project_dir"], ignore_errors=True)


class TestDemoRun:
    """The scripted demo should solve its task end to end."""

    def test_demo_submits(self, demo_result):
        """The demo run should end with a submission."""
        assert demo_result["exit_status"] == "Submitted"
        assert "calculator.py" in demo_result["submission"]

    def test_demo_fixes_the_bug(self, demo_result):
        """The agent should have actually edited the broken file."""
        calculator = (demo_result["project_dir"] / "calculator.py").read_text()
        assert "a + b" in calculator
        assert "a - b" not in calculator

    def test_demo_tests_pass_after_run(self, demo_result):
        """The demo project's tests should pass after the agent's fix."""
        proc = subprocess.run(
            ["python3", "test_calculator.py"],
            cwd=demo_result["project_dir"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert "All tests passed!" in proc.stdout

    def test_demo_shows_failure_before_fix(self, demo_result):
        """The trajectory should show the agent observing the failing test first."""
        trajectory = json.loads(demo_result["trajectory_path"].read_text())
        observations = [m for m in trajectory["messages"] if m.get("role") == "tool"]
        assert any("expected 5" in (m.get("content") or "") for m in observations)

    def test_demo_writes_trajectory(self, demo_result):
        """The trajectory file should be valid JSON with the full record."""
        trajectory = json.loads(demo_result["trajectory_path"].read_text())
        assert trajectory["info"]["exit_status"] == "Submitted"
        assert len(trajectory["messages"]) > 4
        assert trajectory["info"]["model_stats"]["api_calls"] == 4


class TestCli:
    """Smoke tests for the command-line interface."""

    def _capture_model_kwargs(self, monkeypatch):
        captured = {}

        def fake_model(**kwargs):
            captured.update(kwargs)
            return object()

        class FakeAgent:
            n_calls = 0
            cost = 0.0

            def __init__(self, model, env, **config):
                pass

            def run(self, task):
                return {"exit_status": "Submitted", "submission": "done"}

        monkeypatch.setattr("nano_swe_agent.run.LitellmModel", fake_model)
        monkeypatch.setattr("nano_swe_agent.run.PrintingAgent", FakeAgent)
        return captured

    def test_cli_demo_flag(self, capsys):
        """`nano_swe_agent --demo` should run the demo and exit 0."""
        assert main(["--demo"]) == 0
        out = capsys.readouterr().out
        assert "Submitted" in out

    def test_cli_requires_task_or_demo(self):
        """`nano_swe_agent` with no arguments should fail with a usage error."""
        with pytest.raises(SystemExit):
            main([])

    def test_cli_requires_model(self, monkeypatch):
        """A task without a model (and no NSA_MODEL) should fail with a usage error."""
        monkeypatch.delenv("NSA_MODEL", raising=False)
        with pytest.raises(SystemExit):
            main(["do something"])

    def test_cli_passes_model_kwargs_json(self, monkeypatch):
        """`--model-kwargs` should pass a JSON object through to LitellmModel."""
        captured = self._capture_model_kwargs(monkeypatch)

        result = main([
            "do something",
            "-m",
            "openai/gpt-5.4-mini",
            "--model-kwargs",
            '{"reasoning": {"effort": "medium"}}',
        ])

        assert result == 0
        assert captured["model_kwargs"] == {"reasoning": {"effort": "medium"}}

    def test_cli_reads_model_kwargs_from_env(self, monkeypatch):
        """NSA_MODEL_KWARGS should be the env equivalent of --model-kwargs."""
        captured = self._capture_model_kwargs(monkeypatch)
        monkeypatch.setenv("NSA_MODEL", "openai/gpt-5.4-mini")
        monkeypatch.setenv("NSA_MODEL_KWARGS", '{"reasoning": {"effort": "medium"}}')

        result = main(["do something"])

        assert result == 0
        assert captured["model_kwargs"] == {"reasoning": {"effort": "medium"}}
