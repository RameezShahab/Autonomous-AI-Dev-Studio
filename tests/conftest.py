"""
tests/conftest.py
=================
Shared pytest fixtures for the AI Dev Studio test suite.
"""

import asyncio
import os
import sys

import pytest
from dotenv import load_dotenv

# Ensure the project root is on sys.path so imports resolve
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Load environment variables for tests (e.g. GOOGLE_API_KEY)
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


@pytest.fixture(scope="session")
def event_loop():
    """Create a session-scoped event loop for all async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()
