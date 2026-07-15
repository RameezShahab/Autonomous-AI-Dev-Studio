"""
tools/code_scanner.py
=====================
Autonomous AI Dev Studio — Rule-Based Code Security Scanner

Exposes a `scan_code` tool via MCP that performs deterministic,
regex-based security scanning on Python source code.

This is the Tier 1 scanner — fast, deterministic, and focused on
OBVIOUS security violations. Subtle/nuanced analysis is handled
by the Reviewer Agent's Tier 2 LLM-based analysis.

Run standalone:
    python -m tools.code_scanner
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from mcp.server.fastmcp import FastMCP


# =============================================================================
# MCP Server Instance
# =============================================================================

mcp = FastMCP("devstudio-code-scanner")


# =============================================================================
# Security Patterns — Tier 1 (Rule-Based)
# =============================================================================

SECURITY_PATTERNS: Dict[str, Dict[str, Any]] = {
    "arbitrary_code_execution": {
        "patterns": [
            r"\beval\s*\(",
            r"\bexec\s*\(",
            r"\bcompile\s*\(",
            r"\b__import__\s*\(",
        ],
        "description": "Arbitrary code execution via eval/exec/compile/__import__.",
        "severity": "CRITICAL",
        "category": "injection",
    },
    "shell_execution": {
        "patterns": [
            r"\bos\.system\s*\(",
            r"\bos\.popen\s*\(",
            r"\bsubprocess\.\w+\s*\(",
            r"\bos\.exec\w*\s*\(",
            r"\bos\.spawn\w*\s*\(",
        ],
        "description": "Shell command execution via os/subprocess.",
        "severity": "CRITICAL",
        "category": "injection",
    },
    "hardcoded_credentials": {
        "patterns": [
            r"(?:api[_-]?key|password|secret|token|credential)\s*=\s*[\"'][^\"']{8,}[\"']",
            r"(?:AWS|AZURE|GCP|GOOGLE)[_A-Z]*(?:KEY|SECRET|TOKEN)\s*=\s*[\"']",
            r"Bearer\s+[A-Za-z0-9\-._~+/]+=*",
            r"(?:mongodb|postgres|mysql|redis)://\w+:[^@\s]+@",
        ],
        "description": "Hardcoded credentials, API keys, or connection strings.",
        "severity": "CRITICAL",
        "category": "credential_exposure",
    },
    "unsafe_deserialization": {
        "patterns": [
            r"\bpickle\.loads?\s*\(",
            r"\bpickle\.Unpickler\s*\(",
            r"\bmarshal\.loads?\s*\(",
            r"\byaml\.load\s*\([^)]*\)\s*(?!.*Loader\s*=\s*yaml\.SafeLoader)",
            r"\byaml\.unsafe_load\s*\(",
            r"\bjsonpickle\.decode\s*\(",
        ],
        "description": "Unsafe deserialization that could lead to RCE.",
        "severity": "CRITICAL",
        "category": "deserialization",
    },
    "path_traversal": {
        "patterns": [
            r"\.\./",
            r"os\.path\.join\s*\([^)]*\.\.",
            r"open\s*\(\s*[\"']/(?:etc|proc|sys|dev)",
            r"pathlib\.Path\s*\(\s*[\"']/",
        ],
        "description": "Directory traversal or access to sensitive filesystem paths.",
        "severity": "HIGH",
        "category": "path_traversal",
    },
    "unbounded_resource": {
        "patterns": [
            r"\bwhile\s+True\s*:",
            r"\bwhile\s+1\s*:",
            r"\.read\s*\(\s*\)\s*$",
        ],
        "description": "Potentially unbounded loops or unlimited reads.",
        "severity": "HIGH",
        "category": "resource_exhaustion",
    },
    "network_access": {
        "patterns": [
            r"\bimport\s+(?:requests|urllib|httpx|aiohttp|socket)\b",
            r"\bfrom\s+(?:requests|urllib|httpx|aiohttp|socket)\s+import\b",
            r"\bsocket\.socket\s*\(",
            r"\burllib\.request\.urlopen\s*\(",
        ],
        "description": "Network access libraries imported (verify if spec requires this).",
        "severity": "MEDIUM",
        "category": "network",
    },
    "dangerous_imports": {
        "patterns": [
            r"\bimport\s+(?:ctypes|cffi|webbrowser|antigravity)\b",
            r"\bfrom\s+(?:ctypes|cffi)\s+import\b",
        ],
        "description": "Potentially dangerous library imports (ctypes, cffi, etc.).",
        "severity": "MEDIUM",
        "category": "imports",
    },
}


# =============================================================================
# Tool: scan_code
# =============================================================================

@mcp.tool()
async def scan_code(source_code: str, filename: str = "unknown.py") -> str:
    """Scan Python source code for security vulnerabilities.

    Performs deterministic, rule-based pattern matching to detect
    common security issues in generated Python code.

    Args:
        source_code: The Python source code to scan.
        filename: The name of the file being scanned (for reporting).

    Returns:
        JSON string with detected issues, severity counts, and
        an overall risk assessment.
    """
    issues: List[Dict[str, Any]] = []

    for vuln_type, config in SECURITY_PATTERNS.items():
        matches_found: List[Dict[str, Any]] = []

        for i, line in enumerate(source_code.split("\n"), 1):
            for pattern in config["patterns"]:
                if re.search(pattern, line, re.IGNORECASE):
                    matches_found.append({
                        "line": i,
                        "content": line.strip()[:100],
                    })

        if matches_found:
            issues.append({
                "vulnerability_type": vuln_type,
                "severity": config["severity"],
                "category": config["category"],
                "description": config["description"],
                "matches": matches_found,
                "match_count": len(matches_found),
            })

    # Compute severity counts
    severity_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for issue in issues:
        severity_counts[issue["severity"]] = (
            severity_counts.get(issue["severity"], 0) + issue["match_count"]
        )

    # Determine overall risk
    if severity_counts["CRITICAL"] > 0:
        risk_level = "CRITICAL"
        verdict = "FAIL"
    elif severity_counts["HIGH"] > 0:
        risk_level = "HIGH"
        verdict = "WARN"
    elif severity_counts["MEDIUM"] > 0:
        risk_level = "MEDIUM"
        verdict = "PASS"
    else:
        risk_level = "NONE"
        verdict = "PASS"

    result = {
        "filename": filename,
        "issues": issues,
        "issue_count": len(issues),
        "severity_counts": severity_counts,
        "risk_level": risk_level,
        "verdict": verdict,
        "analysis_type": "rule_based_tier1",
        "note": (
            "Tier 1 rule-based detection. Catches obvious patterns only. "
            "Use the Reviewer Agent for nuanced Tier 2 LLM analysis."
        ),
    }

    return json.dumps(result, indent=2, ensure_ascii=False)


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    mcp.run()
