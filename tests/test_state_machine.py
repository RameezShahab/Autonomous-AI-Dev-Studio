"""
tests/test_state_machine.py
============================
Level 1: Unit tests for the ProjectState state machine.

Validates:
    1. Valid state transitions follow VALID_TRANSITIONS exactly.
    2. Invalid transitions raise StateError.
    3. Terminal states are immutable.
    4. Retry logic respects max_iterations budget.
    5. Data integrity during phase progression.
    6. Edge cases (empty prompt, boundary iterations).
"""

import pytest

from memory.project_state import (
    VALID_TRANSITIONS,
    CodeArtifact,
    IterationRecord,
    ProjectConfig,
    ProjectState,
    RefinedSpec,
    ReviewResult,
    SecurityCheck,
    StateError,
    TestCase,
    TestResult,
)


# =============================================================================
# Fixtures
# =============================================================================

def make_state(prompt: str = "Build a todo app", **kwargs) -> ProjectState:
    """Helper to build a ProjectState with defaults."""
    return ProjectState(raw_prompt=prompt, **kwargs)


def make_spec() -> RefinedSpec:
    """Build a valid RefinedSpec fixture."""
    return RefinedSpec(
        title="Todo REST API",
        description="A simple REST API for managing todo items.",
        requirements=["Create a CRUD API", "Use FastAPI"],
        test_cases=[
            TestCase(name="test_create", input="POST /todos", expected_output="201")
        ],
        assumptions=["Python 3.12"],
        constraints=["No external databases"],
        file_structure={"main.py": "FastAPI application"},
        dependencies=["fastapi", "uvicorn"],
    )


def make_code() -> CodeArtifact:
    """Build a valid CodeArtifact fixture."""
    return CodeArtifact(
        files={
            "main.py": "from fastapi import FastAPI\napp = FastAPI()\n",
            "utils.py": "def helper(): pass\n",
        },
        entry_point="main.py",
        dependencies=["fastapi"],
        notes="Initial generation",
    )


def make_test_pass() -> TestResult:
    return TestResult(
        exit_code=0,
        stdout="Server started",
        stderr="",
        execution_time_ms=150,
        verdict="pass",
        summary="All good",
    )


def make_test_fail() -> TestResult:
    return TestResult(
        exit_code=1,
        stdout="",
        stderr="ImportError: No module named 'nonexistent'",
        execution_time_ms=80,
        verdict="fail",
        summary="Import error",
    )


def make_review_pass() -> ReviewResult:
    return ReviewResult(
        verdict="PASS",
        checks=[
            SecurityCheck(
                check_id=1,
                check_name="Injection Vectors",
                status="PASS",
                severity="CRITICAL",
            )
        ],
        summary="No issues found",
        recommendation="approve",
    )


def make_review_warn() -> ReviewResult:
    return ReviewResult(
        verdict="WARN",
        checks=[
            SecurityCheck(
                check_id=5,
                check_name="Resource Exhaustion",
                status="FAIL",
                severity="HIGH",
                detail="while True detected",
            )
        ],
        summary="High severity warning",
        recommendation="accept_with_warnings",
    )


def make_review_fail() -> ReviewResult:
    return ReviewResult(
        verdict="FAIL",
        checks=[
            SecurityCheck(
                check_id=1,
                check_name="Injection Vectors",
                status="FAIL",
                severity="CRITICAL",
                detail="eval() detected",
                locations=["main.py:5"],
            )
        ],
        summary="Critical: eval() detected",
        recommendation="reject_and_retry",
    )


# =============================================================================
# Test Class: State Transitions
# =============================================================================

class TestStateTransitions:
    """Verify all valid and invalid transitions."""

    def test_initial_state_is_received(self):
        state = make_state()
        assert state.status == "received"
        assert state.current_iteration == 0
        assert state.refined_spec is None
        assert state.generated_code is None

    def test_valid_happy_path_no_hitl(self):
        """Full pipeline: received → refining → refined → coding → coded →
        testing → tested_pass → reviewing → reviewed_pass → delivered"""
        state = make_state(config=ProjectConfig(hitl_delivery=False))

        state.start_refinement()
        assert state.status == "refining"

        state.set_refined_spec(make_spec())
        assert state.status == "refined"
        assert state.refined_spec.title == "Todo REST API"

        state.start_coding()
        assert state.status == "coding"
        assert state.current_iteration == 1

        state.set_generated_code(make_code())
        assert state.status == "coded"
        assert "main.py" in state.generated_code.files

        state.start_testing()
        assert state.status == "testing"

        state.set_test_result(make_test_pass())
        assert state.status == "tested_pass"
        assert state.test_result.verdict == "pass"

        state.start_review()
        assert state.status == "reviewing"

        state.set_review_result(make_review_pass())
        assert state.status == "reviewed_pass"

        state.mark_delivered()
        assert state.status == "delivered"
        assert state.is_terminal()

    def test_valid_happy_path_with_hitl(self):
        """Pipeline with HITL gates at spec and delivery."""
        state = make_state(
            config=ProjectConfig(hitl_spec_review=True, hitl_delivery=True)
        )

        state.start_refinement()
        state.set_refined_spec(make_spec())

        # HITL spec review
        state.enter_spec_review()
        assert state.status == "hitl_spec_review"

        state.approve_spec()
        assert state.status == "coding"
        state.current_iteration += 1  # simulate start_coding iteration bump

        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_pass())
        state.start_review()
        state.set_review_result(make_review_pass())

        # HITL delivery gate
        state.enter_delivery_review()
        assert state.status == "hitl_delivery"

        state.approve_delivery()
        assert state.status == "delivered"

    def test_invalid_transition_received_to_testing(self):
        """Scenario 8: Invalid transitions are rejected."""
        state = make_state()
        with pytest.raises(StateError, match="Invalid state transition"):
            state.start_testing()

    def test_invalid_transition_received_to_coded(self):
        state = make_state()
        with pytest.raises(StateError):
            state.set_generated_code(make_code())

    def test_invalid_transition_received_to_delivered(self):
        state = make_state()
        with pytest.raises(StateError):
            state.mark_delivered()

    def test_invalid_skip_refining(self):
        """Cannot jump from received directly to refined."""
        state = make_state()
        with pytest.raises(StateError):
            state.set_refined_spec(make_spec())

    def test_terminal_delivered_is_immutable(self):
        """Scenario 8: Terminal states are immutable."""
        state = make_state()
        state.start_refinement()
        state.set_refined_spec(make_spec())
        state.start_coding()
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_pass())
        state.start_review()
        state.set_review_result(make_review_pass())
        state.mark_delivered()
        assert state.is_terminal()

        with pytest.raises(StateError):
            state.start_refinement()

        with pytest.raises(StateError):
            state.mark_failed()

    def test_terminal_failed_is_immutable(self):
        state = make_state()
        state.start_refinement()
        state.set_refined_spec(make_spec())
        state.start_coding()
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_fail())
        state.mark_failed("Max retries exceeded")
        assert state.is_terminal()

        with pytest.raises(StateError):
            state.start_coding()


# =============================================================================
# Test Class: Retry Logic
# =============================================================================

class TestRetryLogic:
    """Validate iteration tracking and retry enforcement."""

    def test_retry_after_test_failure(self):
        """Scenario 5: Test failure triggers retry."""
        state = make_state(config=ProjectConfig(max_iterations=3))
        state.start_refinement()
        state.set_refined_spec(make_spec())

        # Iteration 1 → fail
        state.start_coding()
        assert state.current_iteration == 1
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_fail())
        assert state.status == "tested_fail"

        # Retry
        assert state.can_retry()
        state.retry()
        assert state.status == "coding"

        # Iteration 2
        state.start_coding()
        assert state.current_iteration == 2

    def test_retry_after_review_failure(self):
        """Scenario 6: FAIL verdict triggers retry."""
        state = make_state(config=ProjectConfig(max_iterations=3))
        state.start_refinement()
        state.set_refined_spec(make_spec())

        state.start_coding()
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_pass())
        state.start_review()
        state.set_review_result(make_review_fail())
        assert state.status == "reviewed_fail"

        assert state.can_retry()
        state.retry()
        assert state.status == "coding"

    def test_warn_verdict_does_not_retry(self):
        """Scenario 6: WARN verdict does not block delivery."""
        state = make_state(config=ProjectConfig(max_iterations=3, hitl_delivery=False))
        state.start_refinement()
        state.set_refined_spec(make_spec())
        state.start_coding()
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_pass())
        state.start_review()
        state.set_review_result(make_review_warn())
        assert state.status == "reviewed_pass"  # WARN → reviewed_pass

    def test_max_retries_exhausted(self):
        """Scenario 5: Max retries exceeded causes pipeline failure."""
        state = make_state(config=ProjectConfig(max_iterations=1))
        state.start_refinement()
        state.set_refined_spec(make_spec())
        state.start_coding()
        assert state.current_iteration == 1
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_fail())

        # Budget exhausted
        assert not state.can_retry()
        with pytest.raises(StateError, match="Max iterations"):
            state.retry()

    def test_cannot_retry_from_invalid_state(self):
        state = make_state()
        state.start_refinement()
        state.set_refined_spec(make_spec())
        with pytest.raises(StateError, match="Cannot retry from state"):
            state.retry()

    def test_iteration_history_tracking(self):
        """Verify IterationRecord is created for each iteration."""
        state = make_state(config=ProjectConfig(max_iterations=3))
        state.start_refinement()
        state.set_refined_spec(make_spec())

        # Iteration 1
        state.start_coding()
        assert len(state.iteration_history) == 1
        assert state.iteration_history[0].iteration_number == 1

        state.set_generated_code(make_code())
        assert state.iteration_history[0].code_artifact is not None

        state.start_testing()
        state.set_test_result(make_test_fail())
        assert state.iteration_history[0].outcome == "test_fail"
        assert state.iteration_history[0].test_result is not None

        # Retry → Iteration 2
        state.retry()
        state.start_coding()
        assert len(state.iteration_history) == 2
        assert state.iteration_history[1].iteration_number == 2


# =============================================================================
# Test Class: Data Models
# =============================================================================

class TestDataModels:
    """Validate Pydantic model constraints."""

    def test_empty_prompt_rejected(self):
        """Scenario 1: Reject empty prompt."""
        with pytest.raises(ValueError, match="raw_prompt must not be empty"):
            ProjectState(raw_prompt="")

    def test_whitespace_prompt_rejected(self):
        with pytest.raises(ValueError, match="raw_prompt must not be empty"):
            ProjectState(raw_prompt="   ")

    def test_project_id_is_uuid(self):
        state = make_state()
        import uuid
        # Should not raise — valid UUID
        uuid.UUID(state.project_id)

    def test_config_max_iterations_bounds(self):
        with pytest.raises(Exception):
            ProjectConfig(max_iterations=0)
        with pytest.raises(Exception):
            ProjectConfig(max_iterations=11)

    def test_code_artifact_validation(self):
        code = CodeArtifact(
            files={"main.py": "print('hello')"},
            entry_point="main.py",
        )
        assert code.entry_point in code.files

    def test_security_check_model(self):
        check = SecurityCheck(
            check_id=1,
            check_name="Injection",
            status="FAIL",
            severity="CRITICAL",
            detail="eval() found",
            locations=["main.py:5"],
        )
        assert check.severity == "CRITICAL"

    def test_review_result_verdict_constraint(self):
        with pytest.raises(Exception):
            ReviewResult(
                verdict="MAYBE",  # invalid
                checks=[],
                summary="",
                recommendation="approve",
            )


# =============================================================================
# Test Class: Feedback Compilation
# =============================================================================

class TestFeedbackCompilation:
    """Verify get_feedback_for_retry() produces useful feedback."""

    def test_feedback_from_test_failure(self):
        state = make_state()
        state.start_refinement()
        state.set_refined_spec(make_spec())
        state.start_coding()
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_fail())

        feedback = state.get_feedback_for_retry()
        assert "TEST FAILURE" in feedback
        assert "ImportError" in feedback

    def test_feedback_from_review_failure(self):
        state = make_state()
        state.start_refinement()
        state.set_refined_spec(make_spec())
        state.start_coding()
        state.set_generated_code(make_code())
        state.start_testing()
        state.set_test_result(make_test_pass())
        state.start_review()
        state.set_review_result(make_review_fail())

        feedback = state.get_feedback_for_retry()
        assert "SECURITY ISSUE" in feedback
        assert "eval()" in feedback

    def test_feedback_no_failure(self):
        state = make_state()
        feedback = state.get_feedback_for_retry()
        assert feedback == "No specific feedback."


# =============================================================================
# Test Class: All Valid Transitions Exhaustive
# =============================================================================

class TestValidTransitionsExhaustive:
    """Ensure VALID_TRANSITIONS is complete and no orphan states exist."""

    def test_all_states_have_entries(self):
        """Every state defined in VALID_TRANSITIONS must have a key."""
        all_states = set(VALID_TRANSITIONS.keys())
        all_targets = set()
        for targets in VALID_TRANSITIONS.values():
            all_targets.update(targets)

        # Every target state must also have an entry as a key
        for target in all_targets:
            assert target in all_states, f"State '{target}' is a target but has no key in VALID_TRANSITIONS"

    def test_terminal_states_have_empty_transitions(self):
        assert VALID_TRANSITIONS["delivered"] == []
        assert VALID_TRANSITIONS["failed"] == []

    def test_no_state_transitions_to_received(self):
        """'received' is the only entry point — no state transitions into it."""
        for source, targets in VALID_TRANSITIONS.items():
            assert "received" not in targets, (
                f"State '{source}' transitions to 'received', "
                f"which should be the entry-only state"
            )
