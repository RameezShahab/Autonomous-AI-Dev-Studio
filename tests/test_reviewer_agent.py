"""
tests/test_reviewer_agent.py
==============================
Level 2: Unit tests for the ReviewerAgent's Tier 1 scanning and
verdict computation logic.

Tests the deterministic code path only (no LLM calls needed).
"""

import pytest

from memory.project_state import (
    CodeArtifact,
    ReviewResult,
    SecurityCheck,
    TestResult,
)
from agents.reviewer_agent import ReviewerAgent, SECURITY_PATTERNS


# =============================================================================
# Fixtures
# =============================================================================

def make_code(source: str, filename: str = "main.py") -> CodeArtifact:
    return CodeArtifact(
        files={filename: source},
        entry_point=filename,
    )


def make_test_result() -> TestResult:
    return TestResult(
        exit_code=0, stdout="OK", stderr="", execution_time_ms=100,
        verdict="pass", summary="OK",
    )


# =============================================================================
# Tier 1 Scanning Tests
# =============================================================================

class TestTier1Scanning:
    """Test the deterministic regex scanner directly."""

    def _scan(self, source: str, filename: str = "main.py"):
        # We call the private _run_tier1_scan directly since it doesn't need LLM
        agent = ReviewerAgent.__new__(ReviewerAgent)
        code = make_code(source, filename)
        return agent._run_tier1_scan(code)

    def test_clean_code_all_pass(self):
        checks = self._scan("def hello():\n    print('world')")
        assert all(c.status == "PASS" for c in checks)

    def test_eval_detected_as_critical(self):
        checks = self._scan("result = eval(user_input)")
        injection_checks = [c for c in checks if c.check_name == "Injection Vectors"]
        assert len(injection_checks) > 0
        assert injection_checks[0].status == "FAIL"
        assert injection_checks[0].severity == "CRITICAL"

    def test_os_system_detected(self):
        checks = self._scan("import os\nos.system('ls')")
        injection_checks = [c for c in checks if c.check_name == "Injection Vectors"]
        assert any(c.status == "FAIL" for c in injection_checks)

    def test_hardcoded_password(self):
        checks = self._scan('password = "super_secret_123456"')
        cred_checks = [c for c in checks if c.check_name == "Credential Exposure"]
        assert any(c.status == "FAIL" for c in cred_checks)

    def test_pickle_detected(self):
        checks = self._scan("import pickle\npickle.loads(data)")
        deser_checks = [c for c in checks if c.check_name == "Unsafe Deserialization"]
        assert any(c.status == "FAIL" for c in deser_checks)

    def test_path_traversal_detected(self):
        checks = self._scan('f = open("../../etc/passwd")')
        path_checks = [c for c in checks if c.check_name == "Path Traversal"]
        assert any(c.status == "FAIL" for c in path_checks)

    def test_while_true_detected(self):
        checks = self._scan("while True:\n    pass")
        resource_checks = [c for c in checks if c.check_name == "Resource Exhaustion"]
        assert any(c.status == "FAIL" for c in resource_checks)

    def test_location_tracking(self):
        code = "line1\nresult = eval(x)\nline3"
        checks = self._scan(code)
        injection_checks = [c for c in checks if c.status == "FAIL"]
        assert len(injection_checks) > 0
        # Should report line 2
        assert any("main.py:2" in loc for loc in injection_checks[0].locations)


# =============================================================================
# Verdict Computation Tests
# =============================================================================

class TestVerdictComputation:

    def test_all_pass_verdict(self):
        checks = [
            SecurityCheck(check_id=1, check_name="A", status="PASS", severity="CRITICAL"),
            SecurityCheck(check_id=2, check_name="B", status="PASS", severity="HIGH"),
        ]
        verdict, rec = ReviewerAgent._compute_verdict(checks)
        assert verdict == "PASS"
        assert rec == "approve"

    def test_critical_fail_verdict(self):
        checks = [
            SecurityCheck(check_id=1, check_name="Injection", status="FAIL", severity="CRITICAL"),
        ]
        verdict, rec = ReviewerAgent._compute_verdict(checks)
        assert verdict == "FAIL"
        assert rec == "reject_and_retry"

    def test_high_fail_verdict_is_warn(self):
        checks = [
            SecurityCheck(check_id=1, check_name="Injection", status="PASS", severity="CRITICAL"),
            SecurityCheck(check_id=5, check_name="Resource", status="FAIL", severity="HIGH"),
        ]
        verdict, rec = ReviewerAgent._compute_verdict(checks)
        assert verdict == "WARN"
        assert rec == "accept_with_warnings"


# =============================================================================
# Merge Logic Tests
# =============================================================================

class TestMergeChecks:

    def test_tier1_takes_precedence(self):
        tier1 = [
            SecurityCheck(check_id=1, check_name="A", status="FAIL", severity="CRITICAL"),
        ]
        tier2 = [
            SecurityCheck(check_id=1, check_name="A", status="PASS", severity="CRITICAL"),
        ]
        merged = ReviewerAgent._merge_checks(tier1, tier2)
        assert len(merged) == 1
        assert merged[0].status == "FAIL"  # Tier 1 wins

    def test_tier2_adds_new_checks(self):
        tier1 = [
            SecurityCheck(check_id=1, check_name="A", status="PASS", severity="CRITICAL"),
        ]
        tier2 = [
            SecurityCheck(check_id=6, check_name="New LLM Check", status="WARN", severity="MEDIUM"),
        ]
        merged = ReviewerAgent._merge_checks(tier1, tier2)
        assert len(merged) == 2

    def test_tier2_escalates_when_stricter(self):
        tier1 = [
            SecurityCheck(check_id=1, check_name="A", status="PASS", severity="CRITICAL"),
        ]
        tier2 = [
            SecurityCheck(check_id=1, check_name="A", status="FAIL", severity="CRITICAL",
                          detail="LLM found injection"),
        ]
        merged = ReviewerAgent._merge_checks(tier1, tier2)
        assert merged[0].status == "FAIL"  # Escalated by Tier 2

    def test_sorted_by_check_id(self):
        tier1 = [
            SecurityCheck(check_id=5, check_name="E", status="PASS", severity="HIGH"),
            SecurityCheck(check_id=1, check_name="A", status="PASS", severity="CRITICAL"),
        ]
        merged = ReviewerAgent._merge_checks(tier1, [])
        assert merged[0].check_id == 1
        assert merged[1].check_id == 5
