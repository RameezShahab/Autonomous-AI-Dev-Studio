"""
tests/test_api.py
==================
Level 3: Integration tests for the FastAPI endpoints.

Uses httpx.AsyncClient + app.TestClient to test the API layer
WITHOUT live Gemini or Docker — validates HTTP behavior, validation,
and state management through the API surface.
"""

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from main import app, _projects


# =============================================================================
# Fixtures
# =============================================================================

@pytest_asyncio.fixture
async def client():
    """Async HTTP client bound to the FastAPI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    # Clean up projects after each test
    _projects.clear()


# =============================================================================
# Health Check
# =============================================================================

class TestHealthEndpoint:

    @pytest.mark.asyncio
    async def test_health_returns_200(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["service"] == "ai-dev-studio"
        assert body["version"] == "1.0.0"
        assert "active_projects" in body


# =============================================================================
# POST /project/start — Validation
# =============================================================================

class TestProjectStartValidation:

    @pytest.mark.asyncio
    async def test_empty_prompt_returns_422(self, client):
        """Scenario 1: Reject empty prompt."""
        resp = await client.post("/project/start", json={"prompt": ""})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_whitespace_prompt_returns_422(self, client):
        resp = await client.post("/project/start", json={"prompt": "   "})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_missing_prompt_returns_422(self, client):
        resp = await client.post("/project/start", json={})
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_max_iterations_below_min(self, client):
        resp = await client.post("/project/start", json={
            "prompt": "test", "max_iterations": 0
        })
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_max_iterations_above_max(self, client):
        resp = await client.post("/project/start", json={
            "prompt": "test", "max_iterations": 11
        })
        assert resp.status_code == 422


# =============================================================================
# GET /project/{id}/status — Not Found
# =============================================================================

class TestProjectNotFound:

    @pytest.mark.asyncio
    async def test_status_404_for_nonexistent(self, client):
        resp = await client.get("/project/nonexistent-id/status")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_code_404_for_nonexistent(self, client):
        resp = await client.get("/project/nonexistent-id/code")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_stream_404_for_nonexistent(self, client):
        resp = await client.get("/project/nonexistent-id/stream")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_404_for_nonexistent(self, client):
        resp = await client.delete("/project/nonexistent-id")
        assert resp.status_code == 404


# =============================================================================
# HITL Endpoints — State Conflict
# =============================================================================

class TestHITLConflict:

    @pytest.mark.asyncio
    async def test_approve_spec_404(self, client):
        resp = await client.post("/project/fake-id/approve_spec")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_reject_spec_404(self, client):
        resp = await client.post("/project/fake-id/reject_spec")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_approve_delivery_404(self, client):
        resp = await client.post("/project/fake-id/approve_delivery")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_reject_delivery_404(self, client):
        resp = await client.post("/project/fake-id/reject_delivery")
        assert resp.status_code == 404


# =============================================================================
# GET /projects — List
# =============================================================================

class TestListProjects:

    @pytest.mark.asyncio
    async def test_empty_list(self, client):
        resp = await client.get("/projects")
        assert resp.status_code == 200
        assert resp.json() == []
