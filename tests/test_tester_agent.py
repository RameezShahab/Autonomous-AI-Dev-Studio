"""
tests/test_tester_agent.py
============================
Level 2: Unit tests for the TesterAgent's script building and
result parsing logic.

Tests the deterministic components — script generation, image selection,
and result construction — WITHOUT requiring a live Docker daemon.
"""

import pytest

from memory.project_state import CodeArtifact, TestResult
from agents.tester_agent import TesterAgent


# =============================================================================
# Fixtures
# =============================================================================

def make_code(files=None, entry_point="main.py", deps=None) -> CodeArtifact:
    if files is None:
        files = {"main.py": "print('hello world')"}
    return CodeArtifact(
        files=files,
        entry_point=entry_point,
        dependencies=deps or [],
    )


# =============================================================================
# Script Building Tests
# =============================================================================

class TestScriptBuilding:
    """Validate _build_execution_script generates correct bash scripts."""

    def test_basic_script_structure(self):
        code = make_code()
        script = TesterAgent._build_execution_script(code)

        assert "set -e" in script
        assert "cd /tmp" in script
        assert "python -u 'main.py'" in script

    def test_script_writes_all_files(self):
        code = make_code(files={
            "main.py": "from utils import helper\nhelper()",
            "utils.py": "def helper():\n    print('help')",
        })
        script = TesterAgent._build_execution_script(code)

        assert "cat > 'main.py'" in script
        assert "cat > 'utils.py'" in script
        assert "DEVSTUDIO_EOF" in script

    def test_script_installs_dependencies(self):
        code = make_code(deps=["requests", "pandas"])
        script = TesterAgent._build_execution_script(code)

        assert "pip install" in script
        assert "'requests'" in script
        assert "'pandas'" in script

    def test_script_no_deps_no_pip(self):
        code = make_code(deps=[])
        script = TesterAgent._build_execution_script(code)

        assert "pip install" not in script

    def test_script_executes_correct_entry_point(self):
        code = make_code(
            files={"app.py": "print('app')", "config.py": "X=1"},
            entry_point="app.py"
        )
        script = TesterAgent._build_execution_script(code)

        assert "python -u 'app.py'" in script

    def test_script_preserves_source_code(self):
        source = "def greet(name):\n    return f'Hello, {name}!'\n\nprint(greet('World'))"
        code = make_code(files={"main.py": source})
        script = TesterAgent._build_execution_script(code)

        # The source should appear verbatim in the heredoc
        assert "def greet(name):" in script
        assert "return f'Hello, {name}!'" in script


# =============================================================================
# Agent Configuration Tests
# =============================================================================

class TestTesterAgentConfig:

    def test_default_timeout(self):
        agent = TesterAgent()
        assert agent.timeout_seconds == 30

    def test_custom_timeout(self):
        agent = TesterAgent(timeout_seconds=60)
        assert agent.timeout_seconds == 60

    def test_default_memory_limit(self):
        agent = TesterAgent()
        assert agent.memory_limit == "256m"

    def test_custom_memory_limit(self):
        agent = TesterAgent(memory_limit="512m")
        assert agent.memory_limit == "512m"

    def test_sandbox_image_constant(self):
        assert TesterAgent.SANDBOX_IMAGE == "devstudio-sandbox:latest"

    def test_fallback_image_constant(self):
        assert TesterAgent.FALLBACK_IMAGE == "python:3.12-slim"


# =============================================================================
# TestResult Construction Tests
# =============================================================================

class TestResultConstruction:

    def test_pass_result(self):
        result = TestResult(
            exit_code=0, stdout="OK", stderr="",
            execution_time_ms=150, verdict="pass", summary="OK",
        )
        assert result.verdict == "pass"
        assert result.exit_code == 0

    def test_fail_result(self):
        result = TestResult(
            exit_code=1, stdout="", stderr="Error",
            execution_time_ms=50, verdict="fail", summary="Failed",
        )
        assert result.verdict == "fail"

    def test_timeout_result(self):
        result = TestResult(
            exit_code=-1, stdout="", stderr="Timeout",
            execution_time_ms=30000, verdict="timeout", summary="Timed out",
        )
        assert result.verdict == "timeout"

    def test_error_result(self):
        result = TestResult(
            exit_code=-1, stdout="", stderr="Docker not running",
            execution_time_ms=10, verdict="error", summary="Infra error",
        )
        assert result.verdict == "error"
