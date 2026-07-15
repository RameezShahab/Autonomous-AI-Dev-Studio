"""
main.py
=======
FastAPI backend for the Autonomous AI Dev Studio.

Endpoints:
    POST /project/start                  — Submit prompt, start pipeline
    GET  /project/{id}/stream            — SSE stream for real-time events
    GET  /project/{id}/status            — Get pipeline status
    POST /project/{id}/approve_spec      — HITL: Approve refined spec
    POST /project/{id}/reject_spec       — HITL: Reject refined spec
    POST /project/{id}/approve_delivery  — HITL: Approve final delivery
    POST /project/{id}/reject_delivery   — HITL: Reject final delivery
    GET  /project/{id}/code              — Download generated code
    GET  /projects                       — List all projects
    DELETE /project/{id}                 — Cancel a pipeline
    GET  /health                         — Health check

Architecture:
    - In-memory project store (dict) keyed by project_id.
    - Background orchestration via asyncio tasks.
    - SSE via asyncio.Queue per subscriber with bounded queues.
    - HITL gates: pipeline pauses until human approves/rejects.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Dict, List, Optional

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

from agents.orchestrator import DevStudioOrchestrator
from memory.project_state import ProjectConfig, ProjectState

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# =============================================================================
# Pydantic Request / Response Models
# =============================================================================

class ProjectStartRequest(BaseModel):
    """Payload for POST /project/start."""
    prompt: str
    max_iterations: int = Field(ge=1, le=10, default=3)
    hitl_spec_review: bool = False
    hitl_delivery: bool = True
    execution_timeout_seconds: int = Field(ge=5, le=120, default=30)


class ProjectStartResponse(BaseModel):
    """Response from POST /project/start."""
    project_id: str
    status: str
    prompt: str
    max_iterations: int
    message: str


class ProjectStatusResponse(BaseModel):
    """Status response for a project."""
    project_id: str
    status: str
    current_iteration: int
    max_iterations: int
    spec_title: Optional[str] = None
    files_generated: Optional[List[str]] = None
    test_verdict: Optional[str] = None
    review_verdict: Optional[str] = None


class ProjectSummary(BaseModel):
    """Summary for listing."""
    project_id: str
    prompt_preview: str
    status: str
    current_iteration: int
    max_iterations: int
    created_at: str


# =============================================================================
# In-Memory Project Store
# =============================================================================

class ProjectRecord:
    """Wraps a ProjectState with API-layer metadata."""

    def __init__(self, state: ProjectState):
        self.state: ProjectState = state
        self.sse_subscribers: List[asyncio.Queue] = []
        self.orchestration_task: Optional[asyncio.Task] = None
        self.created_at: datetime = datetime.now(timezone.utc)

    async def broadcast(self, event_type: str, data: dict) -> None:
        """Push an SSE event to all subscribers."""
        payload = {"event": event_type, "data": data}
        dead_queues = []
        for queue in list(self.sse_subscribers):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                logger.warning("SSE subscriber queue full, marking for removal")
                dead_queues.append(queue)
        for q in dead_queues:
            try:
                self.sse_subscribers.remove(q)
            except ValueError:
                pass


# Global store
_projects: Dict[str, ProjectRecord] = {}


# =============================================================================
# Background Orchestration
# =============================================================================

async def _run_orchestration(record: ProjectRecord) -> None:
    """Run the pipeline orchestration as a background task."""
    orchestrator = DevStudioOrchestrator(record)
    await orchestrator.run_pipeline()


def _on_orchestration_done(task: asyncio.Task) -> None:
    """Callback for orchestration task completion."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc:
        logger.error(f"Orchestration task failed: {exc}")


# =============================================================================
# Application Lifecycle
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Clean up background tasks on shutdown."""
    yield
    for record in _projects.values():
        if record.orchestration_task and not record.orchestration_task.done():
            record.orchestration_task.cancel()
    _projects.clear()


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title="Autonomous AI Dev Studio",
    description=(
        "A multi-agent pipeline that transforms natural language prompts "
        "into tested, security-reviewed Python code. Built on the "
        "Antigravity Python SDK with Docker-sandboxed code execution."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# POST /project/start
# =============================================================================

@app.post(
    "/project/start",
    response_model=ProjectStartResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a new dev pipeline",
)
async def start_project(request: ProjectStartRequest) -> ProjectStartResponse:
    """Submit a prompt and start the autonomous dev pipeline."""
    if not request.prompt.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Prompt must not be empty or whitespace-only.",
        )

    config = ProjectConfig(
        max_iterations=request.max_iterations,
        hitl_spec_review=request.hitl_spec_review,
        hitl_delivery=request.hitl_delivery,
        execution_timeout_seconds=request.execution_timeout_seconds,
    )

    state = ProjectState(raw_prompt=request.prompt.strip(), config=config)
    record = ProjectRecord(state=state)
    _projects[state.project_id] = record

    # Launch orchestration in background
    record.orchestration_task = asyncio.create_task(_run_orchestration(record))
    record.orchestration_task.add_done_callback(_on_orchestration_done)

    return ProjectStartResponse(
        project_id=state.project_id,
        status=state.status,
        prompt=state.raw_prompt,
        max_iterations=request.max_iterations,
        message="Pipeline started. Connect to /project/{id}/stream for real-time events.",
    )


# =============================================================================
# GET /project/{id}/stream — SSE
# =============================================================================

@app.get(
    "/project/{project_id}/stream",
    summary="Stream pipeline events (SSE)",
)
async def stream_project(project_id: str, request: Request):
    """Server-Sent Events stream for real-time pipeline updates."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    record = _projects[project_id]

    # Handle reconnection to completed pipeline
    if record.state.is_terminal():
        async def completed_generator():
            data = {
                "status": record.state.status,
                "message": f"Pipeline already {record.state.status}.",
            }
            yield f"event: pipeline_{record.state.status}\ndata: {json.dumps(data)}\n\n"

        return StreamingResponse(
            completed_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    queue: asyncio.Queue = asyncio.Queue(maxsize=100)
    record.sse_subscribers.append(queue)

    async def event_generator():
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield "event: keepalive\ndata: {}\n\n"
                    continue

                event_type = payload["event"]
                data_json = json.dumps(payload["data"])
                yield f"event: {event_type}\ndata: {data_json}\n\n"

                # End stream on terminal events
                if event_type in (
                    "pipeline_delivered", "pipeline_failed", "pipeline_error",
                    "hitl_spec_review", "hitl_delivery",
                ):
                    break
        except asyncio.CancelledError:
            pass
        finally:
            try:
                record.sse_subscribers.remove(queue)
            except ValueError:
                pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# GET /project/{id}/status
# =============================================================================

@app.get(
    "/project/{project_id}/status",
    response_model=ProjectStatusResponse,
    summary="Get pipeline status",
)
async def get_project_status(project_id: str) -> ProjectStatusResponse:
    """Return the current status of a pipeline."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    state = _projects[project_id].state
    return ProjectStatusResponse(
        project_id=project_id,
        status=state.status,
        current_iteration=state.current_iteration,
        max_iterations=state.config.max_iterations,
        spec_title=state.refined_spec.title if state.refined_spec else None,
        files_generated=(
            list(state.generated_code.files.keys())
            if state.generated_code else None
        ),
        test_verdict=state.test_result.verdict if state.test_result else None,
        review_verdict=state.review_result.verdict if state.review_result else None,
    )


# =============================================================================
# HITL Endpoints
# =============================================================================

@app.post(
    "/project/{project_id}/approve_spec",
    summary="HITL: Approve the refined specification",
)
async def approve_spec(project_id: str):
    """Approve the PM Agent's specification and continue the pipeline."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    record = _projects[project_id]
    if record.state.status != "hitl_spec_review":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Project is not awaiting spec review. Status: '{record.state.status}'",
        )

    # Resume pipeline in background
    orchestrator = DevStudioOrchestrator(record)
    record.orchestration_task = asyncio.create_task(
        orchestrator.resume_after_spec_approval()
    )
    record.orchestration_task.add_done_callback(_on_orchestration_done)

    return {"project_id": project_id, "message": "Spec approved. Pipeline resuming."}


@app.post(
    "/project/{project_id}/reject_spec",
    summary="HITL: Reject the refined specification",
)
async def reject_spec(project_id: str):
    """Reject the specification and halt the pipeline."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    record = _projects[project_id]
    if record.state.status != "hitl_spec_review":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Project is not awaiting spec review. Status: '{record.state.status}'",
        )

    record.state.reject_spec()
    await record.broadcast("spec_rejected", {
        "project_id": project_id,
        "message": "Specification rejected by human reviewer.",
    })

    return {"project_id": project_id, "message": "Spec rejected."}


@app.post(
    "/project/{project_id}/approve_delivery",
    summary="HITL: Approve final code delivery",
)
async def approve_delivery(project_id: str):
    """Approve the final code and mark as delivered."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    record = _projects[project_id]
    if record.state.status != "hitl_delivery":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Project is not awaiting delivery approval. Status: '{record.state.status}'",
        )

    orchestrator = DevStudioOrchestrator(record)
    await orchestrator.resume_after_delivery_approval()

    return {
        "project_id": project_id,
        "message": "Code approved and delivered.",
        "files": list(record.state.generated_code.files.keys()),
    }


@app.post(
    "/project/{project_id}/reject_delivery",
    summary="HITL: Reject final delivery",
)
async def reject_delivery(project_id: str):
    """Reject the delivery. If retries remain, send back to coding."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    record = _projects[project_id]
    if record.state.status != "hitl_delivery":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Project is not awaiting delivery approval. Status: '{record.state.status}'",
        )

    record.state.reject_delivery()
    status_msg = record.state.status

    await record.broadcast("delivery_rejected", {
        "project_id": project_id,
        "new_status": status_msg,
        "message": f"Delivery rejected. Status: {status_msg}",
    })

    return {"project_id": project_id, "status": status_msg, "message": "Delivery rejected."}


# =============================================================================
# GET /project/{id}/code — Download Generated Code
# =============================================================================

@app.get(
    "/project/{project_id}/code",
    summary="Download generated code",
)
async def get_project_code(project_id: str):
    """Return the generated code artifact."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    state = _projects[project_id].state
    if state.generated_code is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No code has been generated yet.",
        )

    return state.generated_code.model_dump()


# =============================================================================
# Utility Endpoints
# =============================================================================

@app.get(
    "/projects",
    response_model=List[ProjectSummary],
    summary="List all projects",
)
async def list_projects() -> List[ProjectSummary]:
    """Return a list of all projects."""
    return [
        ProjectSummary(
            project_id=pid,
            prompt_preview=record.state.raw_prompt[:80],
            status=record.state.status,
            current_iteration=record.state.current_iteration,
            max_iterations=record.state.config.max_iterations,
            created_at=record.state.created_at,
        )
        for pid, record in _projects.items()
    ]


@app.delete(
    "/project/{project_id}",
    summary="Cancel a pipeline",
    status_code=status.HTTP_200_OK,
)
async def cancel_project(project_id: str):
    """Cancel a running pipeline and remove it."""
    if project_id not in _projects:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )

    record = _projects[project_id]
    if record.orchestration_task and not record.orchestration_task.done():
        record.orchestration_task.cancel()

    await record.broadcast("pipeline_error", {"message": "Pipeline cancelled by user."})
    del _projects[project_id]

    return {"project_id": project_id, "message": "Pipeline cancelled."}


@app.get("/health", summary="Health check")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "ai-dev-studio",
        "active_projects": len(_projects),
        "version": "1.0.0",
    }


# =============================================================================
# CLI Entrypoint
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
