"""
tools/docker_mcp_server.py
==========================
Autonomous AI Dev Studio — Docker MCP Server

Exposes a `docker_execute` tool via the Model Context Protocol (MCP)
that executes Python code in ephemeral Docker containers with strict
security constraints.

This is REAL Docker execution — no mocking, no simulation.

Security constraints applied at container runtime:
    --network=none              No network access
    --read-only                 Read-only root filesystem
    --memory=256m               Memory cap
    --cpus=0.5                  CPU cap
    --cap-drop=ALL              Drop all Linux capabilities
    --security-opt=no-new-privileges

Run standalone:
    python -m tools.docker_mcp_server
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)


# =============================================================================
# MCP Server Instance
# =============================================================================

mcp = FastMCP("devstudio-docker-executor")


# =============================================================================
# Tool: docker_execute
# =============================================================================

@mcp.tool()
async def docker_execute(
    code_files: dict,
    entry_point: str,
    dependencies: list = [],
    timeout_seconds: int = 30,
    memory_limit: str = "256m",
) -> str:
    """Execute Python code in an isolated Docker container.

    Spins up an ephemeral container with strict security constraints,
    writes the code files, installs dependencies, executes the entry
    point, and returns the result.

    The container is ALWAYS destroyed after execution, regardless of
    outcome. No state persists between calls.

    Args:
        code_files: Dictionary mapping filename to source code content.
        entry_point: The main Python file to execute.
        dependencies: List of pip packages to install before execution.
        timeout_seconds: Maximum execution time (5-120 seconds).
        memory_limit: Container memory limit (e.g., "256m", "512m").

    Returns:
        JSON string with exit_code, stdout, stderr, execution_time_ms,
        and verdict.
    """
    import asyncio
    import docker
    from docker.errors import ContainerError, ImageNotFound, APIError

    # Validate inputs
    timeout_seconds = max(5, min(timeout_seconds, 120))
    if entry_point not in code_files:
        return json.dumps({
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Entry point '{entry_point}' not found in code_files: {list(code_files.keys())}",
            "execution_time_ms": 0,
            "verdict": "error",
        })

    start_time = time.monotonic()

    # Build the execution script
    script_lines = ["set -e", "cd /tmp"]

    for filename, source in code_files.items():
        script_lines.append(f"cat > '{filename}' << 'DEVSTUDIO_EOF'")
        script_lines.append(source)
        script_lines.append("DEVSTUDIO_EOF")

    if dependencies:
        deps = " ".join(f"'{dep}'" for dep in dependencies)
        script_lines.append(
            f"pip install --quiet --disable-pip-version-check {deps} 2>/dev/null || true"
        )

    script_lines.append(f"python -u '{entry_point}'")
    script = "\n".join(script_lines)

    # Execute in Docker (sync operations run in thread pool)
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        _execute_in_docker,
        script,
        timeout_seconds,
        memory_limit,
        start_time,
    )

    return json.dumps(result, indent=2, ensure_ascii=False)


def _execute_in_docker(
    script: str,
    timeout_seconds: int,
    memory_limit: str,
    start_time: float,
) -> dict:
    """Synchronous Docker execution — runs in a thread pool.

    This function uses the real Docker SDK to create, run, and
    destroy an ephemeral container.
    """
    import docker
    from docker.errors import ContainerError, ImageNotFound, APIError

    client = docker.from_env()
    container = None

    # Select image
    image = "devstudio-sandbox:latest"
    try:
        client.images.get(image)
    except Exception:
        image = "python:3.12-slim"
        logger.info(f"Custom sandbox image not found, using {image}")

    try:
        container = client.containers.run(
            image=image,
            command=["bash", "-c", script],
            entrypoint="/bin/bash",
            detach=True,
            # Security constraints — ALL REAL
            network_mode="none",
            read_only=True,
            mem_limit=memory_limit,
            memswap_limit=memory_limit,
            nano_cpus=500_000_000,  # 0.5 CPUs
            cap_drop=["ALL"],
            security_opt=["no-new-privileges"],
            tmpfs={"/tmp": "size=64m", "/workspace": "size=64m"},
        )

        result = container.wait(timeout=timeout_seconds)
        exit_code = result.get("StatusCode", -1)

        stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
        stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")

        elapsed = int((time.monotonic() - start_time) * 1000)

        verdict = "pass" if exit_code == 0 else "fail"

        return {
            "exit_code": exit_code,
            "stdout": stdout[-5000:],
            "stderr": stderr[-5000:],
            "execution_time_ms": elapsed,
            "verdict": verdict,
        }

    except ContainerError as e:
        elapsed = int((time.monotonic() - start_time) * 1000)
        return {
            "exit_code": e.exit_status,
            "stdout": "",
            "stderr": str(e)[-5000:],
            "execution_time_ms": elapsed,
            "verdict": "fail",
        }

    except ImageNotFound:
        elapsed = int((time.monotonic() - start_time) * 1000)
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Docker image '{image}' not found.",
            "execution_time_ms": elapsed,
            "verdict": "error",
        }

    except APIError as e:
        elapsed = int((time.monotonic() - start_time) * 1000)
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Docker API error: {str(e)[:500]}",
            "execution_time_ms": elapsed,
            "verdict": "error",
        }

    except Exception as e:
        elapsed = int((time.monotonic() - start_time) * 1000)
        return {
            "exit_code": -1,
            "stdout": "",
            "stderr": f"Unexpected error: {str(e)[:500]}",
            "execution_time_ms": elapsed,
            "verdict": "error",
        }

    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except Exception as cleanup_err:
                logger.warning(f"Failed to remove container: {cleanup_err}")


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    mcp.run()
