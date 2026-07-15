"""
memory/project_state.py
=======================
Autonomous AI Dev Studio — State Management Layer

Canonical data models and state machine for the dev pipeline.
Uses Pydantic v2 for strict runtime validation.

Lifecycle:
    received → refining → refined → [hitl_spec_review] → coding → coded →
    testing → tested_pass/tested_fail → reviewing →
    reviewed_pass/reviewed_fail → [hitl_delivery] → delivered / failed
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


# =============================================================================
# Exceptions
# =============================================================================

class StateError(Exception):
    """Raised for invalid state transitions or operations on the pipeline."""
    pass


# =============================================================================
# Valid State Transitions — Source of Truth
# =============================================================================

VALID_TRANSITIONS: Dict[str, List[str]] = {
    "received": ["refining"],
    "refining": ["refined"],
    "refined": ["hitl_spec_review", "coding"],
    "hitl_spec_review": ["coding", "refined"],  # human can reject back to refined
    "coding": ["coded"],
    "coded": ["testing"],
    "testing": ["tested_pass", "tested_fail"],
    "tested_pass": ["reviewing"],
    "tested_fail": ["coding", "failed"],  # retry or exhaust budget
    "reviewing": ["reviewed_pass", "reviewed_fail"],
    "reviewed_pass": ["hitl_delivery", "delivered"],
    "reviewed_fail": ["coding", "failed"],  # retry or exhaust budget
    "hitl_delivery": ["delivered", "coding"],  # human can reject back to coding
    "delivered": [],  # terminal
    "failed": [],     # terminal
}


# =============================================================================
# Data Models
# =============================================================================

class TestCase(BaseModel):
    """A test case defined by the PM Agent."""
    name: str
    input: str
    expected_output: str
    type: Literal["unit", "integration", "edge_case"] = "unit"


class RefinedSpec(BaseModel):
    """Output from the PM Agent — structured technical specification."""
    title: str
    description: str
    assumptions: List[str] = Field(default_factory=list)
    requirements: List[str]
    constraints: List[str] = Field(default_factory=list)
    test_cases: List[TestCase] = Field(default_factory=list)
    file_structure: Dict[str, str] = Field(default_factory=dict)
    dependencies: List[str] = Field(default_factory=list)


class CodeArtifact(BaseModel):
    """Output from the Developer Agent — generated Python code."""
    files: Dict[str, str]       # filename → source code
    entry_point: str            # Main file to execute
    dependencies: List[str] = Field(default_factory=list)
    notes: str = ""


class TestResult(BaseModel):
    """Output from the Tester Agent — Docker execution result."""
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    execution_time_ms: int = 0
    verdict: Literal["pass", "fail", "timeout", "error"]
    summary: str = ""


class SecurityCheck(BaseModel):
    """A single security check performed by the Reviewer Agent."""
    check_id: int
    check_name: str
    status: Literal["PASS", "FAIL", "WARN"]
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    detail: str = ""
    locations: List[str] = Field(default_factory=list)


class ReviewResult(BaseModel):
    """Output from the Reviewer Agent — security audit verdict."""
    verdict: Literal["PASS", "FAIL", "WARN"]
    checks: List[SecurityCheck] = Field(default_factory=list)
    summary: str = ""
    recommendation: Literal["approve", "accept_with_warnings", "reject_and_retry"]


class IterationRecord(BaseModel):
    """Record of a single pipeline iteration (for retry history)."""
    iteration_number: int
    code_artifact: Optional[CodeArtifact] = None
    test_result: Optional[TestResult] = None
    review_result: Optional[ReviewResult] = None
    started_at: str
    completed_at: Optional[str] = None
    outcome: Literal["success", "test_fail", "review_fail", "error"] = "error"


class ProjectConfig(BaseModel):
    """Runtime configuration for a pipeline execution."""
    max_iterations: int = Field(ge=1, le=10, default=3)
    hitl_spec_review: bool = False
    hitl_delivery: bool = True
    execution_timeout_seconds: int = Field(ge=5, le=120, default=30)
    container_memory_limit: str = "256m"


# =============================================================================
# ProjectState — Core State Machine
# =============================================================================

class ProjectState(BaseModel):
    """
    The single source of truth for an entire dev pipeline session.

    All state transitions are validated against VALID_TRANSITIONS.
    Invalid transitions raise StateError.
    """

    project_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_prompt: str
    status: str = "received"
    config: ProjectConfig = Field(default_factory=ProjectConfig)

    # Agent outputs — populated progressively
    refined_spec: Optional[RefinedSpec] = None
    generated_code: Optional[CodeArtifact] = None
    test_result: Optional[TestResult] = None
    review_result: Optional[ReviewResult] = None

    # Retry tracking
    current_iteration: int = 0
    iteration_history: List[IterationRecord] = Field(default_factory=list)

    # Timestamps
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # -----------------------------------------------------------------
    # Validators
    # -----------------------------------------------------------------

    @model_validator(mode="after")
    def _validate_project_params(self) -> "ProjectState":
        if not self.raw_prompt or not self.raw_prompt.strip():
            raise ValueError("raw_prompt must not be empty")
        return self

    # -----------------------------------------------------------------
    # State Transition — The Core Enforcement
    # -----------------------------------------------------------------

    def _transition(self, new_status: str) -> None:
        """Validate and execute a state transition.

        Raises:
            StateError: If the transition is not in VALID_TRANSITIONS.
        """
        allowed = VALID_TRANSITIONS.get(self.status, [])
        if new_status not in allowed:
            raise StateError(
                f"Invalid state transition: '{self.status}' → '{new_status}'. "
                f"Allowed transitions from '{self.status}': {allowed}"
            )
        self.status = new_status
        self.updated_at = datetime.now(timezone.utc).isoformat()

    # -----------------------------------------------------------------
    # Phase 1: PM Refinement
    # -----------------------------------------------------------------

    def start_refinement(self) -> None:
        """Transition to 'refining' — PM Agent starts work."""
        self._transition("refining")

    def set_refined_spec(self, spec: RefinedSpec) -> None:
        """Record the PM Agent's output and transition to 'refined'.

        Raises:
            StateError: If not currently in 'refining' state.
        """
        self._transition("refined")
        self.refined_spec = spec

    # -----------------------------------------------------------------
    # HITL: Spec Review
    # -----------------------------------------------------------------

    def enter_spec_review(self) -> None:
        """Transition to HITL spec review gate."""
        self._transition("hitl_spec_review")

    def approve_spec(self) -> None:
        """Human approves the spec — transition to coding."""
        self._transition("coding")

    def reject_spec(self) -> None:
        """Human rejects the spec — transition back to refined for re-entry."""
        self._transition("refined")

    # -----------------------------------------------------------------
    # Phase 2: Code Generation
    # -----------------------------------------------------------------

    def start_coding(self) -> None:
        """Transition to 'coding' — Developer Agent starts work."""
        if self.status != "coding":
            self._transition("coding")
        self.current_iteration += 1

        # Create a new iteration record
        record = IterationRecord(
            iteration_number=self.current_iteration,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        self.iteration_history.append(record)

    def set_generated_code(self, code: CodeArtifact) -> None:
        """Record the Developer Agent's output and transition to 'coded'.

        Raises:
            StateError: If not currently in 'coding' state.
        """
        self._transition("coded")
        self.generated_code = code

        # Update current iteration record
        if self.iteration_history:
            self.iteration_history[-1].code_artifact = code

    # -----------------------------------------------------------------
    # Phase 3: Testing
    # -----------------------------------------------------------------

    def start_testing(self) -> None:
        """Transition to 'testing' — Tester Agent starts work."""
        self._transition("testing")

    def set_test_result(self, result: TestResult) -> None:
        """Record the Tester Agent's output.

        Transitions to 'tested_pass' or 'tested_fail' based on verdict.

        Raises:
            StateError: If not currently in 'testing' state.
        """
        self.test_result = result

        # Update current iteration record
        if self.iteration_history:
            self.iteration_history[-1].test_result = result

        if result.verdict == "pass":
            self._transition("tested_pass")
        else:
            self._transition("tested_fail")
            if self.iteration_history:
                self.iteration_history[-1].outcome = "test_fail"
                self.iteration_history[-1].completed_at = (
                    datetime.now(timezone.utc).isoformat()
                )

    # -----------------------------------------------------------------
    # Phase 4: Security Review
    # -----------------------------------------------------------------

    def start_review(self) -> None:
        """Transition to 'reviewing' — Reviewer Agent starts work."""
        self._transition("reviewing")

    def set_review_result(self, result: ReviewResult) -> None:
        """Record the Reviewer Agent's output.

        Transitions to 'reviewed_pass' or 'reviewed_fail' based on verdict.

        Raises:
            StateError: If not currently in 'reviewing' state.
        """
        self.review_result = result

        # Update current iteration record
        if self.iteration_history:
            self.iteration_history[-1].review_result = result

        if result.verdict in ("PASS", "WARN"):
            self._transition("reviewed_pass")
            if self.iteration_history:
                self.iteration_history[-1].outcome = "success"
                self.iteration_history[-1].completed_at = (
                    datetime.now(timezone.utc).isoformat()
                )
        else:
            self._transition("reviewed_fail")
            if self.iteration_history:
                self.iteration_history[-1].outcome = "review_fail"
                self.iteration_history[-1].completed_at = (
                    datetime.now(timezone.utc).isoformat()
                )

    # -----------------------------------------------------------------
    # Retry Logic
    # -----------------------------------------------------------------

    def can_retry(self) -> bool:
        """Check if the pipeline has retries remaining."""
        return self.current_iteration < self.config.max_iterations

    def retry(self) -> None:
        """Transition back to 'coding' for a retry iteration.

        Raises:
            StateError: If no retries remain or not in a retryable state.
        """
        if not self.can_retry():
            raise StateError(
                f"Max iterations ({self.config.max_iterations}) exceeded. "
                f"Current iteration: {self.current_iteration}"
            )
        if self.status not in ("tested_fail", "reviewed_fail", "hitl_delivery"):
            raise StateError(
                f"Cannot retry from state '{self.status}'. "
                f"Must be in 'tested_fail', 'reviewed_fail', or 'hitl_delivery'."
            )
        self._transition("coding")

    # -----------------------------------------------------------------
    # HITL: Delivery Gate
    # -----------------------------------------------------------------

    def enter_delivery_review(self) -> None:
        """Transition to HITL delivery gate."""
        self._transition("hitl_delivery")

    def approve_delivery(self) -> None:
        """Human approves delivery — mark as delivered."""
        self._transition("delivered")

    def reject_delivery(self) -> None:
        """Human rejects delivery — transition back to coding for revision."""
        if not self.can_retry():
            self._transition("failed")
        else:
            self._transition("coding")

    # -----------------------------------------------------------------
    # Terminal States
    # -----------------------------------------------------------------

    def mark_delivered(self) -> None:
        """Mark the pipeline as successfully delivered."""
        self._transition("delivered")

    def mark_failed(self, reason: str = "") -> None:
        """Mark the pipeline as failed."""
        self._transition("failed")

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    def get_feedback_for_retry(self) -> str:
        """Compile feedback from the latest failed iteration for the Developer."""
        feedback_parts = []

        if self.test_result and self.test_result.verdict != "pass":
            feedback_parts.append(
                f"TEST FAILURE (exit_code={self.test_result.exit_code}):\n"
                f"stdout: {self.test_result.stdout}\n"
                f"stderr: {self.test_result.stderr}"
            )

        if self.review_result and self.review_result.verdict == "FAIL":
            failed_checks = [
                c for c in self.review_result.checks if c.status == "FAIL"
            ]
            for check in failed_checks:
                feedback_parts.append(
                    f"SECURITY ISSUE [{check.severity}] {check.check_name}: "
                    f"{check.detail}"
                )

        return "\n\n".join(feedback_parts) if feedback_parts else "No specific feedback."

    def is_terminal(self) -> bool:
        """Check if the pipeline is in a terminal state."""
        return self.status in ("delivered", "failed")
