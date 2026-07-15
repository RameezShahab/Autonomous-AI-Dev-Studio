"""
agents/orchestrator.py
======================
DevStudio Orchestrator — Drives the pipeline state machine.

Coordinates PM, Developer, Tester, and Reviewer agents in a strict
deterministic sequence with retry logic and SSE broadcasting.

Pipeline Flow:
    1. PM Agent refines the raw prompt → RefinedSpec
    2. Developer Agent generates code → CodeArtifact
    3. Tester Agent executes in Docker → TestResult
    4. If test fails and retries remain → back to step 2
    5. Reviewer Agent audits security → ReviewResult
    6. If review fails and retries remain → back to step 2
    7. HITL delivery gate → delivered/failed
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Coroutine, Optional

from agents.pm_agent import PMAgent, PMAgentError, PromptRejectedError
from agents.developer_agent import DeveloperAgent, DeveloperAgentError
from agents.tester_agent import TesterAgent, TesterAgentError
from agents.reviewer_agent import ReviewerAgent, ReviewerAgentError
from memory.project_state import ProjectState

logger = logging.getLogger(__name__)


class DevStudioOrchestrator:
    """
    Coordinates the execution of the dev pipeline state machine.

    Each agent call is a real, async operation — no mocking.
    The orchestrator itself generates no code and makes no judgments;
    it only routes and enforces the state machine.
    """

    def __init__(self, record: Any):
        """
        Initialize the orchestrator with a project record.

        Args:
            record: A ProjectRecord instance containing state and broadcast method.
        """
        self.record = record
        self.state: ProjectState = record.state
        self.broadcast = record.broadcast

        # Initialize real subagents
        self.pm_agent = PMAgent()
        self.developer_agent = DeveloperAgent()
        self.tester_agent = TesterAgent(
            timeout_seconds=self.state.config.execution_timeout_seconds,
            memory_limit=self.state.config.container_memory_limit,
        )
        self.reviewer_agent = ReviewerAgent()

    # -----------------------------------------------------------------
    # Main Pipeline Entry Point
    # -----------------------------------------------------------------

    async def run_pipeline(self) -> None:
        """Run the full dev pipeline lifecycle.

        This is the top-level method that drives the state machine
        from 'received' to 'delivered' or 'failed'.
        """
        try:
            await self.broadcast("pipeline_started", {
                "project_id": self.state.project_id,
                "raw_prompt": self.state.raw_prompt,
                "max_iterations": self.state.config.max_iterations,
            })

            # === Phase 1: PM Refinement ===
            await self._run_pm_refinement()

            # === Phase 1.5: HITL Spec Review (optional) ===
            if self.state.config.hitl_spec_review:
                self.state.enter_spec_review()
                await self.broadcast("hitl_spec_review", {
                    "project_id": self.state.project_id,
                    "refined_spec": self.state.refined_spec.model_dump(),
                    "message": "Specification awaiting human approval.",
                })
                # Pipeline pauses here — resumed by approve_spec/reject_spec endpoint
                return

            # === Phase 2-4: Code → Test → Review Loop ===
            await self._run_code_test_review_loop()

        except PromptRejectedError as e:
            logger.warning(f"Prompt rejected: {e}")
            self.state.mark_failed(str(e))
            await self.broadcast("pipeline_error", {
                "project_id": self.state.project_id,
                "error": str(e),
                "phase": "pm_refinement",
            })

        except Exception as e:
            logger.exception(f"Pipeline orchestration failed: {e}")
            error_msg = str(e)
            if "GOOGLE_API_KEY" in error_msg:
                error_msg = "GOOGLE_API_KEY is not set. Please add your API key to the .env file."

            try:
                if not self.state.is_terminal():
                    self.state.mark_failed(error_msg)
                await self.broadcast("pipeline_error", {
                    "project_id": self.state.project_id,
                    "error": error_msg,
                })
            except Exception as broadcast_err:
                logger.error(f"Failed to broadcast error: {broadcast_err}")

    # -----------------------------------------------------------------
    # Phase 1: PM Refinement
    # -----------------------------------------------------------------

    async def _run_pm_refinement(self) -> None:
        """Route to PM Agent for prompt refinement."""
        self.state.start_refinement()
        await self.broadcast("pm_started", {
            "project_id": self.state.project_id,
            "status": "refining",
        })

        spec = await self.pm_agent.refine_prompt(self.state.raw_prompt)
        self.state.set_refined_spec(spec)

        await self.broadcast("pm_completed", {
            "project_id": self.state.project_id,
            "status": "refined",
            "spec_title": spec.title,
            "requirements_count": len(spec.requirements),
            "test_cases_count": len(spec.test_cases),
        })

    # -----------------------------------------------------------------
    # Phase 2-4: Code → Test → Review Loop
    # -----------------------------------------------------------------

    async def _run_code_test_review_loop(self) -> None:
        """Execute the iterative code/test/review loop with retries."""

        for iteration in range(1, self.state.config.max_iterations + 1):
            # --- Code Generation ---
            code = await self._run_code_generation(iteration)

            # --- Testing ---
            test_passed = await self._run_testing()
            if not test_passed:
                if self.state.can_retry():
                    self.state.retry()
                    await self.broadcast("retry", {
                        "project_id": self.state.project_id,
                        "iteration": iteration,
                        "reason": "test_failure",
                        "feedback": self.state.get_feedback_for_retry(),
                    })
                    continue
                else:
                    self.state.mark_failed("Max retries exceeded after test failures.")
                    await self.broadcast("pipeline_failed", {
                        "project_id": self.state.project_id,
                        "reason": "max_retries_exceeded",
                        "phase": "testing",
                    })
                    return

            # --- Security Review ---
            review_passed = await self._run_security_review()
            if not review_passed:
                if self.state.can_retry():
                    self.state.retry()
                    await self.broadcast("retry", {
                        "project_id": self.state.project_id,
                        "iteration": iteration,
                        "reason": "review_failure",
                        "feedback": self.state.get_feedback_for_retry(),
                    })
                    continue
                else:
                    self.state.mark_failed("Max retries exceeded after review failures.")
                    await self.broadcast("pipeline_failed", {
                        "project_id": self.state.project_id,
                        "reason": "max_retries_exceeded",
                        "phase": "review",
                    })
                    return

            # === All gates passed — proceed to delivery ===
            if self.state.config.hitl_delivery:
                self.state.enter_delivery_review()
                await self.broadcast("hitl_delivery", {
                    "project_id": self.state.project_id,
                    "generated_code": self.state.generated_code.model_dump(),
                    "test_result": self.state.test_result.model_dump(),
                    "review_result": self.state.review_result.model_dump(),
                    "message": "Code awaiting human approval before delivery.",
                })
                # Pipeline pauses here — resumed by approve_delivery endpoint
                return
            else:
                self.state.mark_delivered()
                await self.broadcast("pipeline_delivered", {
                    "project_id": self.state.project_id,
                    "files": list(self.state.generated_code.files.keys()),
                    "iterations_used": self.state.current_iteration,
                })
                return

        # Should not reach here, but safety net
        self.state.mark_failed("Pipeline loop exhausted without resolution.")

    # -----------------------------------------------------------------
    # Individual Phase Runners
    # -----------------------------------------------------------------

    async def _run_code_generation(self, iteration: int) -> None:
        """Route to Developer Agent for code generation."""
        self.state.start_coding()
        await self.broadcast("developer_started", {
            "project_id": self.state.project_id,
            "iteration": iteration,
            "status": "coding",
        })

        # Determine if this is a retry
        previous_code = None
        test_feedback = "N/A"
        review_feedback = "N/A"

        if iteration > 1:
            # Get feedback from previous iteration
            feedback = self.state.get_feedback_for_retry()
            if self.state.test_result and self.state.test_result.verdict != "pass":
                test_feedback = feedback
            if self.state.review_result and self.state.review_result.verdict == "FAIL":
                review_feedback = feedback
            previous_code = self.state.generated_code

        code = await self.developer_agent.generate_code(
            spec=self.state.refined_spec,
            iteration=iteration,
            max_iterations=self.state.config.max_iterations,
            previous_code=previous_code,
            test_feedback=test_feedback,
            review_feedback=review_feedback,
        )

        self.state.set_generated_code(code)

        await self.broadcast("developer_completed", {
            "project_id": self.state.project_id,
            "iteration": iteration,
            "files": list(code.files.keys()),
            "entry_point": code.entry_point,
            "status": "coded",
        })

        return code

    async def _run_testing(self) -> bool:
        """Route to Tester Agent for Docker execution."""
        self.state.start_testing()
        await self.broadcast("tester_started", {
            "project_id": self.state.project_id,
            "status": "testing",
        })

        result = await self.tester_agent.execute_code(self.state.generated_code)
        self.state.set_test_result(result)

        await self.broadcast("tester_completed", {
            "project_id": self.state.project_id,
            "verdict": result.verdict,
            "exit_code": result.exit_code,
            "execution_time_ms": result.execution_time_ms,
            "stdout_preview": result.stdout[:200],
            "stderr_preview": result.stderr[:200],
        })

        return result.verdict == "pass"

    async def _run_security_review(self) -> bool:
        """Route to Reviewer Agent for security audit."""
        self.state.start_review()
        await self.broadcast("reviewer_started", {
            "project_id": self.state.project_id,
            "status": "reviewing",
        })

        result = await self.reviewer_agent.review_code(
            code=self.state.generated_code,
            test_result=self.state.test_result,
        )
        self.state.set_review_result(result)

        await self.broadcast("reviewer_completed", {
            "project_id": self.state.project_id,
            "verdict": result.verdict,
            "recommendation": result.recommendation,
            "summary": result.summary,
            "checks_count": len(result.checks),
        })

        # WARN is acceptable — only FAIL triggers retry
        return result.verdict in ("PASS", "WARN")

    # -----------------------------------------------------------------
    # Resume Methods (called after HITL gates)
    # -----------------------------------------------------------------

    async def resume_after_spec_approval(self) -> None:
        """Resume the pipeline after human approves the spec."""
        self.state.approve_spec()
        await self.broadcast("spec_approved", {
            "project_id": self.state.project_id,
        })
        await self._run_code_test_review_loop()

    async def resume_after_delivery_approval(self) -> None:
        """Resume the pipeline after human approves delivery."""
        self.state.approve_delivery()
        await self.broadcast("pipeline_delivered", {
            "project_id": self.state.project_id,
            "files": list(self.state.generated_code.files.keys()),
            "iterations_used": self.state.current_iteration,
        })
