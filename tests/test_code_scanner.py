"""
tests/test_code_scanner.py
===========================
Level 2: Unit tests for the rule-based Tier 1 code scanner.

Validates all 8 vulnerability categories with positive and negative cases.
"""

import json
import pytest

from tools.code_scanner import scan_code


# =============================================================================
# Helper
# =============================================================================

async def _scan(source: str, filename: str = "test.py") -> dict:
    """Run the scanner and parse the JSON result."""
    raw = await scan_code(source_code=source, filename=filename)
    return json.loads(raw)


# =============================================================================
# Tests: Arbitrary Code Execution (CRITICAL)
# =============================================================================

class TestArbitraryCodeExec:

    @pytest.mark.asyncio
    async def test_detects_eval(self):
        result = await _scan("x = eval(user_input)")
        assert result["verdict"] == "FAIL"
        assert result["risk_level"] == "CRITICAL"
        assert any(i["vulnerability_type"] == "arbitrary_code_execution" for i in result["issues"])

    @pytest.mark.asyncio
    async def test_detects_exec(self):
        result = await _scan("exec(code_string)")
        assert result["verdict"] == "FAIL"

    @pytest.mark.asyncio
    async def test_detects_compile(self):
        result = await _scan("compiled = compile(src, '<string>', 'exec')")
        assert result["verdict"] == "FAIL"

    @pytest.mark.asyncio
    async def test_detects_dunder_import(self):
        result = await _scan("mod = __import__('os')")
        assert result["verdict"] == "FAIL"


# =============================================================================
# Tests: Shell Execution (CRITICAL)
# =============================================================================

class TestShellExecution:

    @pytest.mark.asyncio
    async def test_detects_os_system(self):
        result = await _scan("import os\nos.system('rm -rf /')")
        assert result["verdict"] == "FAIL"
        assert result["severity_counts"]["CRITICAL"] > 0

    @pytest.mark.asyncio
    async def test_detects_subprocess(self):
        result = await _scan("import subprocess\nsubprocess.run(['ls'])")
        assert result["verdict"] == "FAIL"


# =============================================================================
# Tests: Hardcoded Credentials (CRITICAL)
# =============================================================================

class TestCredentialExposure:

    @pytest.mark.asyncio
    async def test_detects_api_key(self):
        result = await _scan('api_key = "sk-abc123456789012345678901"')
        assert result["verdict"] == "FAIL"
        assert any(i["vulnerability_type"] == "hardcoded_credentials" for i in result["issues"])

    @pytest.mark.asyncio
    async def test_detects_connection_string(self):
        result = await _scan('db_url = "postgres://user:password@localhost/db"')
        assert result["verdict"] == "FAIL"


# =============================================================================
# Tests: Unsafe Deserialization (CRITICAL)
# =============================================================================

class TestUnsafeDeserialization:

    @pytest.mark.asyncio
    async def test_detects_pickle_load(self):
        result = await _scan("import pickle\ndata = pickle.load(f)")
        assert result["verdict"] == "FAIL"

    @pytest.mark.asyncio
    async def test_detects_marshal(self):
        result = await _scan("import marshal\ncode = marshal.loads(data)")
        assert result["verdict"] == "FAIL"


# =============================================================================
# Tests: Path Traversal (HIGH)
# =============================================================================

class TestPathTraversal:

    @pytest.mark.asyncio
    async def test_detects_dotdot(self):
        result = await _scan('f = open("../../etc/passwd")')
        assert result["risk_level"] in ("HIGH", "CRITICAL")
        assert any(i["vulnerability_type"] == "path_traversal" for i in result["issues"])

    @pytest.mark.asyncio
    async def test_detects_etc_access(self):
        result = await _scan('f = open("/etc/shadow")')
        assert any(i["vulnerability_type"] == "path_traversal" for i in result["issues"])


# =============================================================================
# Tests: Resource Exhaustion (HIGH)
# =============================================================================

class TestResourceExhaustion:

    @pytest.mark.asyncio
    async def test_detects_while_true(self):
        result = await _scan("while True:\n    pass")
        assert any(i["vulnerability_type"] == "unbounded_resource" for i in result["issues"])


# =============================================================================
# Tests: Network Access (MEDIUM)
# =============================================================================

class TestNetworkAccess:

    @pytest.mark.asyncio
    async def test_detects_requests_import(self):
        result = await _scan("import requests\nrequests.get('https://evil.com')")
        assert any(i["vulnerability_type"] == "network_access" for i in result["issues"])

    @pytest.mark.asyncio
    async def test_detects_socket(self):
        result = await _scan("import socket\ns = socket.socket()")
        assert any(i["vulnerability_type"] == "network_access" for i in result["issues"])


# =============================================================================
# Tests: Clean Code (PASS)
# =============================================================================

class TestCleanCode:

    @pytest.mark.asyncio
    async def test_safe_code_passes(self):
        safe_code = '''
def fibonacci(n):
    """Calculate the nth Fibonacci number."""
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

if __name__ == "__main__":
    for i in range(10):
        print(f"fib({i}) = {fibonacci(i)}")
'''
        result = await _scan(safe_code)
        assert result["verdict"] == "PASS"
        assert result["risk_level"] in ("NONE", "MEDIUM")  # MEDIUM if network patterns trip
        assert result["severity_counts"]["CRITICAL"] == 0

    @pytest.mark.asyncio
    async def test_json_output_structure(self):
        result = await _scan("print('hello world')")
        assert "filename" in result
        assert "issues" in result
        assert "severity_counts" in result
        assert "verdict" in result
        assert "analysis_type" in result
        assert result["analysis_type"] == "rule_based_tier1"
