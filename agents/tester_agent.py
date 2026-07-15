"""
agents/tester_agent.py
======================
Tester Agent — Executes generated Python code inside ephemeral Docker
containers and reports factual execution results.

This agent does NOT mock Docker execution. It uses the real Docker SDK
(docker-py) to spin up ephemeral containers with strict security
constraints, execute the code, and capture stdout/stderr/exit_code.

Architecture:
    1. Receive a CodeArtifact from the Orchestrator.
    2. Call the Docker MCP server's docker_execute tool.
    3. Parse the container output into a TestResult.
    4. Return the result without interpretation.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Optional

from memory.project_state import CodeArtifact, TestResult

logger = logging.getLogger(__name__)


class TesterAgentError(Exception):
    """Raised when the Tester Agent encounters an infrastructure error."""
    pass


class TesterAgent:
    """
    Executes generated code in Docker containers.

    Uses the Docker SDK directly for real, non-mocked execution.
    Each execution spins up an ephemeral container with:
      - No network access (--network=none)
      - Read-only filesystem (--read-only)
      - Memory cap (--memory=256m)
      - CPU cap (--cpus=0.5)
      - All capabilities dropped (--cap-drop=ALL)
      - Non-root execution
    """

    SANDBOX_IMAGE = "devstudio-sandbox:latest"
    FALLBACK_IMAGE = "python:3.12-slim"

    def __init__(
        self,
        timeout_seconds: int = 30,
        memory_limit: str = "256m",
        docker_client: Optional[Any] = None,
    ):
        self.timeout_seconds = timeout_seconds
        self.memory_limit = memory_limit
        self._docker_client = docker_client

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    async def execute_code(self, code: CodeArtifact) -> TestResult:
        """Execute generated code in an ephemeral Docker container.

        Args:
            code: The CodeArtifact containing files, entry_point, and deps.

        Returns:
            A TestResult with exit_code, stdout, stderr, timing, and verdict.
        """
        start_time = time.monotonic()

        try:
            # Run Docker execution in a thread pool (Docker SDK is sync)
            result = await asyncio.get_event_loop().run_in_executor(
                None,
                self._execute_in_container,
                code,
            )
            return result

        except asyncio.TimeoutError:
            elapsed = int((time.monotonic() - start_time) * 1000)
            logger.warning(f"Code execution timed out after {self.timeout_seconds}s")
            return TestResult(
                exit_code=-1,
                stdout="",
                stderr=f"Execution timed out after {self.timeout_seconds} seconds",
                execution_time_ms=elapsed,
                verdict="timeout",
                summary=f"Container killed after {self.timeout_seconds}s timeout.",
            )

        except Exception as e:
            elapsed = int((time.monotonic() - start_time) * 1000)
            logger.error(f"Docker execution error: {e}")
            return TestResult(
                exit_code=-1,
                stdout="",
                stderr=str(e),
                execution_time_ms=elapsed,
                verdict="error",
                summary=f"Infrastructure error: {str(e)[:200]}",
            )

    # -----------------------------------------------------------------
    # Docker Execution — REAL, NOT MOCKED
    # -----------------------------------------------------------------

    def _execute_in_container(self, code: CodeArtifact) -> TestResult:
        """Spin up an ephemeral Docker container and execute the code.

        This method runs synchronously (called from a thread pool).
        It uses the real Docker SDK — no mocking, no simulation.
        """
        import docker
        from docker.errors import ContainerError, ImageNotFound, APIError

        start_time = time.monotonic()
        client = self._docker_client or docker.from_env()

        # Select the image — prefer the custom sandbox, fall back to vanilla
        image = self._get_image(client)

        # Build the execution script:
        # 1. Write all code files to /workspace
        # 2. Install any dependencies
        # 3. Execute the entry point
        script = self._build_execution_script(code)

        container = None
        try:
            # Create and run the container with strict security constraints
            container = client.containers.run(
                image=image,
                command=["bash", "-c", script],
                entrypoint="/bin/bash",
                detach=True,
                # --- Security Constraints ---
                network_mode="none",                     # No network access
                read_only=True,                          # Read-only root FS
                mem_limit=self.memory_limit,              # Memory cap
                memswap_limit=self.memory_limit,          # No swap
                nano_cpus=500_000_000,                    # 0.5 CPUs
                cap_drop=["ALL"],                         # Drop all capabilities
                security_opt=["no-new-privileges"],       # No privilege escalation
                tmpfs={"/tmp": "size=64m", "/workspace": "size=64m"},  # Writable tmpfs
                user="1001:1001",                         # Non-root (appuser)
            )

            # Wait for completion with timeout
            result = container.wait(timeout=self.timeout_seconds)
            exit_code = result.get("StatusCode", -1)

            # Capture logs (stdout and stderr)
            stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")

            elapsed = int((time.monotonic() - start_time) * 1000)

            # Determine verdict strictly from exit code
            if exit_code == 0:
                verdict = "pass"
                summary = f"Code executed successfully in {elapsed}ms."
            else:
                verdict = "fail"
                summary = f"Code exited with code {exit_code}. Check stderr for details."

            return TestResult(
                exit_code=exit_code,
                stdout=stdout[-5000:],    # Cap at 5KB to prevent state bloat
                stderr=stderr[-5000:],
                execution_time_ms=elapsed,
                verdict=verdict,
                summary=summary,
            )

        except ContainerError as e:
            elapsed = int((time.monotonic() - start_time) * 1000)
            return TestResult(
                exit_code=e.exit_status,
                stdout="",
                stderr=str(e)[-5000:],
                execution_time_ms=elapsed,
                verdict="fail",
                summary=f"Container error: exit code {e.exit_status}",
            )

        except ImageNotFound:
            elapsed = int((time.monotonic() - start_time) * 1000)
            return TestResult(
                exit_code=-1,
                stdout="",
                stderr=f"Docker image '{image}' not found. Run: docker build -t devstudio-sandbox -f Dockerfile.sandbox .",
                execution_time_ms=elapsed,
                verdict="error",
                summary="Sandbox Docker image not found.",
            )

        except APIError as e:
            elapsed = int((time.monotonic() - start_time) * 1000)
            return TestResult(
                exit_code=-1,
                stdout="",
                stderr=f"Docker API error: {str(e)[:500]}",
                execution_time_ms=elapsed,
                verdict="error",
                summary="Docker daemon error. Is Docker running?",
            )

        finally:
            # ALWAYS clean up the container
            if container is not None:
                try:
                    container.remove(force=True)
                except Exception as cleanup_err:
                    logger.warning(f"Failed to remove container: {cleanup_err}")

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _get_image(self, client: Any) -> str:
        """Select the Docker image — prefer custom sandbox, fall back to vanilla."""
        try:
            client.images.get(self.SANDBOX_IMAGE)
            return self.SANDBOX_IMAGE
        except Exception:
            logger.info(
                f"Custom sandbox image '{self.SANDBOX_IMAGE}' not found. "
                f"Falling back to '{self.FALLBACK_IMAGE}'."
            )
            return self.FALLBACK_IMAGE

    @staticmethod
    def _build_execution_script(code: CodeArtifact) -> str:
        """Build a bash script that writes code files and executes them.

        The script:
        1. Creates all code files in /workspace
        2. Installs pip dependencies (if any)
        3. Executes the entry point file
        """
        lines = [
            "set -e",  # Exit on first error
            "cd /tmp",  # Use tmpfs for writable workspace
        ]

        # Write each file
        for filename, source in code.files.items():
            # Escape single quotes in source code for heredoc
            escaped = source.replace("'", "'\\''")
            lines.append(f"cat > '{filename}' << 'DEVSTUDIO_EOF'")
            lines.append(source)
            lines.append("DEVSTUDIO_EOF")

        # Install dependencies (uses pip from the container)
        if code.dependencies:
            deps = " ".join(f"'{dep}'" for dep in code.dependencies)
            lines.append(f"pip install --quiet --disable-pip-version-check {deps} 2>/dev/null || true")

        # Execute the entry point
        lines.append(f"python -u '{code.entry_point}'")

        return "\n".join(lines)
