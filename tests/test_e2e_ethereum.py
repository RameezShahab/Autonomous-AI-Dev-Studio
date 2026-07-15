"""
tests/test_e2e_ethereum.py
============================
Level 4: End-to-End "Vibe Check" Test

THE TEST:
    "Write a Python script to fetch the current price of Ethereum
     and save it to a JSON file."

This test exercises the REAL pipeline end-to-end:
    1. Submits the Ethereum prompt via the API.
    2. Verifies PM Agent produces a valid RefinedSpec.
    3. Verifies Developer Agent generates real code.
    4. Verifies Tester Agent runs the code in a REAL Docker container.
    5. Verifies Reviewer Agent audits the code.
    6. Verifies the pipeline reaches a terminal state.

Requirements:
    - GOOGLE_API_KEY set in environment
    - Docker daemon running
    - Network access (for pip install in container)

Mark: @pytest.mark.e2e — excluded from default test runs.
Run with: pytest -m e2e -v --timeout=300
"""

import asyncio
import json
import os
import pytest

from memory.project_state import (
    CodeArtifact,
    ProjectConfig,
    ProjectState,
    RefinedSpec,
    ReviewResult,
    TestResult,
)
from agents.pm_agent import PMAgent
from agents.developer_agent import DeveloperAgent
from agents.tester_agent import TesterAgent
from agents.reviewer_agent import ReviewerAgent


# =============================================================================
# Gate: Skip if no API key or no Docker
# =============================================================================

API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("GOOGLE_API_KEY")
SKIP_NO_KEY = pytest.mark.skipif(
    not API_KEY,
    reason="API Key not set — cannot run live LLM tests",
)

def _docker_available() -> bool:
    try:
        import docker
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False

SKIP_NO_DOCKER = pytest.mark.skipif(
    not _docker_available(),
    reason="Docker daemon not available — cannot run container tests",
)


# =============================================================================
# The Ethereum Prompt
# =============================================================================

ETHEREUM_PROMPT = (
    "Write a Python script to fetch the current price of Ethereum "
    "and save it to a JSON file."
)


# =============================================================================
# E2E Test: Full Pipeline
# =============================================================================

@pytest.mark.e2e
@SKIP_NO_KEY
class TestEthereumPipelineE2E:
    """
    End-to-end test: Ethereum price fetcher through the full pipeline.

    This test class runs each phase sequentially, storing results as
    class-level attributes so later phases can use earlier outputs.
    """

    # Shared state across test methods (order matters)
    _spec: RefinedSpec = None
    _code: CodeArtifact = None
    _test_result: TestResult = None
    _review_result: ReviewResult = None

    @pytest.mark.asyncio
    @pytest.mark.timeout(120)
    async def test_01_pm_agent_refines_prompt(self):
        """Phase 1: PM Agent converts the Ethereum prompt into a spec."""
        pm = PMAgent()
        spec = await pm.refine_prompt(ETHEREUM_PROMPT)

        # Validate spec structure (Scenario 2 from Gherkin)
        assert isinstance(spec, RefinedSpec)
        assert spec.title, "Spec title must not be empty"
        assert len(spec.requirements) >= 1, "Must have at least 1 requirement"
        assert len(spec.test_cases) >= 1, "Must have at least 1 test case"

        # Store for next phase
        TestEthereumPipelineE2E._spec = spec
        print(f"\n[PASS] PM Agent produced spec: '{spec.title}'")
        print(f"   Requirements: {len(spec.requirements)}")
        print(f"   Test Cases: {len(spec.test_cases)}")
        print(f"   Dependencies: {spec.dependencies}")

    @pytest.mark.asyncio
    @pytest.mark.timeout(120)
    async def test_02_developer_agent_generates_code(self):
        """Phase 2: Developer Agent generates Python code from spec."""
        spec = TestEthereumPipelineE2E._spec
        if spec is None:
            pytest.skip("PM Agent did not produce a spec")

        dev = DeveloperAgent()
        code = await dev.generate_code(
            spec=spec,
            iteration=1,
            max_iterations=3,
        )

        # Validate code structure (Scenario 3 from Gherkin)
        assert isinstance(code, CodeArtifact)
        assert len(code.files) >= 1, "Must generate at least 1 file"
        assert code.entry_point in code.files, \
            f"Entry point '{code.entry_point}' not in files: {list(code.files.keys())}"

        # Sanity: entry point file should contain Python code
        entry_source = code.files[code.entry_point]
        assert len(entry_source) > 20, "Entry point file seems too short"

        # Store for next phase
        TestEthereumPipelineE2E._code = code
        print(f"\n[PASS] Developer Agent generated {len(code.files)} file(s):")
        for fname, src in code.files.items():
            print(f"   {fname}: {len(src)} chars")
        print(f"   Entry point: {code.entry_point}")
        print(f"   Dependencies: {code.dependencies}")

    @pytest.mark.asyncio
    @pytest.mark.timeout(120)
    @SKIP_NO_DOCKER
    async def test_03_tester_agent_executes_in_docker(self):
        """Phase 3: Tester Agent runs the code in a REAL Docker container."""
        code = TestEthereumPipelineE2E._code
        if code is None:
            pytest.skip("Developer Agent did not produce code")

        tester = TesterAgent(timeout_seconds=60, memory_limit="256m")
        result = await tester.execute_code(code)

        # Validate test result structure (Scenario 4 from Gherkin)
        assert isinstance(result, TestResult)
        assert isinstance(result.exit_code, int)
        assert result.verdict in ("pass", "fail", "timeout", "error")
        assert result.execution_time_ms > 0

        # Store for next phase
        TestEthereumPipelineE2E._test_result = result
        print(f"\n{'[PASS]' if result.verdict == 'pass' else '[WARN]'} Tester Agent verdict: {result.verdict}")
        print(f"   Exit code: {result.exit_code}")
        print(f"   Execution time: {result.execution_time_ms}ms")
        if result.stdout:
            print(f"   stdout (preview): {result.stdout[:300]}")
        if result.stderr:
            print(f"   stderr (preview): {result.stderr[:300]}")

    @pytest.mark.asyncio
    @pytest.mark.timeout(120)
    async def test_04_reviewer_agent_audits_code(self):
        """Phase 4: Reviewer Agent performs security audit."""
        code = TestEthereumPipelineE2E._code
        if code is None:
            pytest.skip("No code to review")

        # If no test result (Docker skipped), create a synthetic pass
        test_result = TestEthereumPipelineE2E._test_result or TestResult(
            exit_code=0, stdout="(skipped)", stderr="",
            execution_time_ms=0, verdict="pass", summary="Docker skipped",
        )

        reviewer = ReviewerAgent()
        review = await reviewer.review_code(code=code, test_result=test_result)

        # Validate review structure (Scenario 6 from Gherkin)
        assert isinstance(review, ReviewResult)
        assert review.verdict in ("PASS", "FAIL", "WARN")
        assert len(review.checks) >= 1, "Must have at least 1 check"
        assert review.recommendation in (
            "approve", "accept_with_warnings", "reject_and_retry"
        )

        TestEthereumPipelineE2E._review_result = review
        print(f"\n{'[PASS]' if review.verdict in ('PASS', 'WARN') else '[FAIL]'} "
              f"Reviewer verdict: {review.verdict}")
        print(f"   Recommendation: {review.recommendation}")
        print(f"   Checks performed: {len(review.checks)}")
        for check in review.checks:
            icon = "[PASS]" if check.status == "PASS" else "[WARN]" if check.status == "WARN" else "[FAIL]"
            print(f"   {icon} [{check.severity}] {check.check_name}: {check.status}")

    @pytest.mark.asyncio
    async def test_05_pipeline_state_machine_integrity(self):
        """Phase 5: Verify the state machine can drive this data through."""
        spec = TestEthereumPipelineE2E._spec
        code = TestEthereumPipelineE2E._code
        if spec is None or code is None:
            pytest.skip("Missing spec or code")

        # Drive the state machine with real data
        state = ProjectState(
            raw_prompt=ETHEREUM_PROMPT,
            config=ProjectConfig(max_iterations=3, hitl_delivery=False),
        )

        state.start_refinement()
        state.set_refined_spec(spec)
        state.start_coding()
        state.set_generated_code(code)
        state.start_testing()

        test_result = TestEthereumPipelineE2E._test_result or TestResult(
            exit_code=0, stdout="OK", stderr="",
            execution_time_ms=100, verdict="pass", summary="OK",
        )
        state.set_test_result(test_result)

        if test_result.verdict == "pass":
            state.start_review()
            review = TestEthereumPipelineE2E._review_result or ReviewResult(
                verdict="PASS", checks=[], summary="OK", recommendation="approve",
            )
            state.set_review_result(review)

            if review.verdict in ("PASS", "WARN"):
                state.mark_delivered()
                assert state.status == "delivered"
                assert state.is_terminal()
                print("\n[PASS] State machine reached 'delivered' - pipeline integrity verified")
            else:
                assert state.status == "reviewed_fail"
                print("\n[WARN] Review failed - retry would be triggered")
        else:
            assert state.status == "tested_fail"
            print("\n[WARN] Test failed - retry would be triggered")


# =============================================================================
# Quick Smoke Test (No API Key Required)
# =============================================================================

class TestPipelineSmoke:
    """Verify the pipeline can be assembled with synthetic data."""

    @pytest.mark.asyncio
    async def test_synthetic_full_pipeline(self):
        """Drive the full state machine with hardcoded synthetic data."""
        state = ProjectState(
            raw_prompt=ETHEREUM_PROMPT,
            config=ProjectConfig(max_iterations=3, hitl_delivery=False),
        )

        # Phase 1: Synthetic spec
        state.start_refinement()
        state.set_refined_spec(RefinedSpec(
            title="Ethereum Price Fetcher",
            description="Fetch ETH/USD price and save to JSON",
            requirements=[
                "Fetch current ETH price from a public API",
                "Save price, timestamp, and currency to a JSON file",
            ],
            test_cases=[],
            dependencies=["requests"],
        ))

        # Phase 2: Synthetic code
        state.start_coding()
        state.set_generated_code(CodeArtifact(
            files={
                "main.py": (
                    "import requests\nimport json\nfrom datetime import datetime\n\n"
                    "def fetch_eth_price():\n"
                    "    url = 'https://api.coingecko.com/api/v3/simple/price'\n"
                    "    params = {'ids': 'ethereum', 'vs_currencies': 'usd'}\n"
                    "    resp = requests.get(url, params=params)\n"
                    "    resp.raise_for_status()\n"
                    "    price = resp.json()['ethereum']['usd']\n"
                    "    return {'price_usd': price, 'timestamp': datetime.utcnow().isoformat(), 'currency': 'ETH'}\n\n"
                    "if __name__ == '__main__':\n"
                    "    data = fetch_eth_price()\n"
                    "    with open('ethereum_price.json', 'w') as f:\n"
                    "        json.dump(data, f, indent=2)\n"
                    "    print(f'ETH Price: ${data[\"price_usd\"]}')\n"
                ),
            },
            entry_point="main.py",
            dependencies=["requests"],
        ))

        # Phase 3: Synthetic test pass
        state.start_testing()
        state.set_test_result(TestResult(
            exit_code=0,
            stdout="ETH Price: $3450.67",
            stderr="",
            execution_time_ms=850,
            verdict="pass",
            summary="Code ran successfully",
        ))

        # Phase 4: Review
        state.start_review()
        state.set_review_result(ReviewResult(
            verdict="PASS",
            checks=[],
            summary="No issues",
            recommendation="approve",
        ))

        # Delivery
        state.mark_delivered()
        assert state.status == "delivered"
        assert state.is_terminal()
        assert state.current_iteration == 1
        assert state.generated_code.entry_point == "main.py"
        assert "requests" in state.generated_code.files["main.py"]
