"""
agents/reviewer_agent.py
========================
Reviewer Agent — Performs static security analysis and code quality
audit on generated Python code using Gemini + rule-based scanning.

Architecture:
    1. Run rule-based Tier 1 scan (regex patterns) for deterministic checks.
    2. Call Gemini for Tier 2 nuanced security analysis.
    3. Merge results into a single ReviewResult.
    4. Return verdict: PASS, FAIL, or WARN.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import yaml

from memory.project_state import (
    CodeArtifact,
    ReviewResult,
    SecurityCheck,
    TestResult,
)

logger = logging.getLogger(__name__)


class ReviewerAgentError(Exception):
    """Raised when the Reviewer Agent encounters an error."""
    pass


# =============================================================================
# Tier 1: Rule-Based Security Patterns (Deterministic)
# =============================================================================

SECURITY_PATTERNS: Dict[str, Dict[str, Any]] = {
    "injection_eval": {
        "patterns": [
            r"\beval\s*\(",
            r"\bexec\s*\(",
            r"\bcompile\s*\(",
            r"\b__import__\s*\(",
        ],
        "check_name": "Injection Vectors",
        "check_id": 1,
        "severity": "CRITICAL",
        "description": "Arbitrary code execution via eval/exec/compile/__import__",
    },
    "shell_execution": {
        "patterns": [
            r"\bos\.system\s*\(",
            r"\bos\.popen\s*\(",
            r"\bsubprocess\.\w+\s*\(",
            r"\bos\.exec\w*\s*\(",
        ],
        "check_name": "Injection Vectors",
        "check_id": 1,
        "severity": "CRITICAL",
        "description": "Shell command execution via os.system/subprocess",
    },
    "credential_exposure": {
        "patterns": [
            r"(?:api[_-]?key|password|secret|token|credential)\s*=\s*[\"'][^\"']{8,}[\"']",
            r"(?:AWS|AZURE|GCP|GOOGLE)[_A-Z]*(?:KEY|SECRET|TOKEN)\s*=\s*[\"']",
            r"Bearer\s+[A-Za-z0-9\-._~+/]+=*",
        ],
        "check_name": "Credential Exposure",
        "check_id": 2,
        "severity": "CRITICAL",
        "description": "Hardcoded credentials, API keys, or secrets",
    },
    "unsafe_deserialization": {
        "patterns": [
            r"\bpickle\.loads?\s*\(",
            r"\bmarshal\.loads?\s*\(",
            r"\byaml\.load\s*\([^)]*\)(?!\s*,\s*Loader\s*=\s*yaml\.SafeLoader)",
            r"\byaml\.unsafe_load\s*\(",
        ],
        "check_name": "Unsafe Deserialization",
        "check_id": 3,
        "severity": "CRITICAL",
        "description": "Deserialization attacks via pickle/marshal/unsafe yaml",
    },
    "path_traversal": {
        "patterns": [
            r"\.\./",
            r"os\.path\.join\s*\([^)]*\.\.",
            r"open\s*\(\s*[\"']/",
        ],
        "check_name": "Path Traversal",
        "check_id": 4,
        "severity": "HIGH",
        "description": "Directory traversal or absolute path access",
    },
    "resource_exhaustion": {
        "patterns": [
            r"\bwhile\s+True\s*:",
            r"\bwhile\s+1\s*:",
        ],
        "check_name": "Resource Exhaustion",
        "check_id": 5,
        "severity": "HIGH",
        "description": "Potentially unbounded loops without break conditions",
    },
}


class ReviewerAgent:
    """
    Performs security analysis on generated Python code.

    Two-tier analysis:
        Tier 1: Deterministic regex-based pattern scanning
        Tier 2: LLM-based nuanced analysis via Gemini
    """

    MODEL = "deepseek/deepseek-chat"

    def __init__(
        self,
        config_path: str = "config/prompts.yaml",
        client: Optional[Any] = None,
    ):
        self.prompts = self._load_prompts(config_path)
        self.client = client or self._create_default_client()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    async def review_code(
        self,
        code: CodeArtifact,
        test_result: TestResult,
    ) -> ReviewResult:
        """Perform a full security review on generated code.

        Args:
            code: The generated CodeArtifact.
            test_result: The test execution result.

        Returns:
            A validated ReviewResult with per-check verdicts.
        """
        # --- Tier 1: Rule-based deterministic scan ---
        tier1_checks = self._run_tier1_scan(code)

        # --- Tier 2: LLM-based nuanced analysis ---
        tier2_checks = await self._run_tier2_analysis(code, test_result)

        # --- Merge results ---
        all_checks = self._merge_checks(tier1_checks, tier2_checks)

        # --- Determine overall verdict ---
        verdict, recommendation = self._compute_verdict(all_checks)

        # Build summary
        critical_fails = [c for c in all_checks if c.status == "FAIL" and c.severity == "CRITICAL"]
        high_fails = [c for c in all_checks if c.status == "FAIL" and c.severity == "HIGH"]

        if critical_fails:
            summary = f"CRITICAL issues found: {', '.join(c.check_name for c in critical_fails)}"
        elif high_fails:
            summary = f"HIGH severity issues: {', '.join(c.check_name for c in high_fails)}"
        else:
            summary = "No critical or high-severity security issues detected."

        result = ReviewResult(
            verdict=verdict,
            checks=all_checks,
            summary=summary,
            recommendation=recommendation,
        )

        logger.info(f"Review complete: {verdict} ({len(all_checks)} checks, {recommendation})")
        return result

    # -----------------------------------------------------------------
    # Tier 1: Rule-Based Scanning
    # -----------------------------------------------------------------

    def _run_tier1_scan(self, code: CodeArtifact) -> List[SecurityCheck]:
        """Run deterministic regex-based security scans."""
        checks: List[SecurityCheck] = []
        seen_check_ids: set = set()

        for pattern_name, config in SECURITY_PATTERNS.items():
            locations: List[str] = []

            for filename, source in code.files.items():
                for i, line in enumerate(source.split("\n"), 1):
                    for pattern in config["patterns"]:
                        if re.search(pattern, line, re.IGNORECASE):
                            locations.append(f"{filename}:{i}")

            check_id = config["check_id"]

            # Only create one check per check_id (merge locations and status)
            if check_id in seen_check_ids:
                for existing in checks:
                    if existing.check_id == check_id:
                        if locations:
                            existing.locations.extend(locations)
                            existing.status = "FAIL"
                            existing.detail = f"{config['description']}. Found at: {', '.join(existing.locations[:5])}"
                continue

            if locations:
                status = "FAIL"
                detail = f"{config['description']}. Found at: {', '.join(locations[:5])}"
                if len(locations) > 5:
                    detail += f" (and {len(locations) - 5} more)"
            else:
                status = "PASS"
                detail = ""

            checks.append(SecurityCheck(
                check_id=check_id,
                check_name=config["check_name"],
                status=status,
                severity=config["severity"],
                detail=detail,
                locations=locations,
            ))
            seen_check_ids.add(check_id)

        return checks

    # -----------------------------------------------------------------
    # Tier 2: LLM-Based Analysis
    # -----------------------------------------------------------------

    async def _run_tier2_analysis(
        self, code: CodeArtifact, test_result: TestResult
    ) -> List[SecurityCheck]:
        """Run LLM-based nuanced security analysis via Gemini."""
        system_prompt = self._build_system_prompt(code, test_result)

        try:
            response_text = await self._call_model(
                system_prompt=system_prompt,
                user_content="Perform a complete security review of this code.",
            )
            parsed = self._parse_json_response(response_text)

            # Extract checks from LLM response
            llm_checks = []
            for check_data in parsed.get("checks", []):
                try:
                    llm_checks.append(SecurityCheck(**check_data))
                except Exception as e:
                    logger.warning(f"Failed to parse LLM check: {e}")

            return llm_checks

        except Exception as e:
            logger.warning(f"Tier 2 LLM analysis failed, using Tier 1 only: {e}")
            return []

    # -----------------------------------------------------------------
    # Verdict Computation
    # -----------------------------------------------------------------

    @staticmethod
    def _compute_verdict(checks: List[SecurityCheck]) -> tuple:
        """Compute overall verdict from individual checks.

        Returns:
            Tuple of (verdict, recommendation).
        """
        has_critical_fail = any(
            c.status == "FAIL" and c.severity == "CRITICAL" for c in checks
        )
        has_high_fail = any(
            c.status == "FAIL" and c.severity == "HIGH" for c in checks
        )

        if has_critical_fail:
            return "FAIL", "reject_and_retry"
        elif has_high_fail:
            return "WARN", "accept_with_warnings"
        else:
            return "PASS", "approve"

    @staticmethod
    def _merge_checks(
        tier1: List[SecurityCheck], tier2: List[SecurityCheck]
    ) -> List[SecurityCheck]:
        """Merge Tier 1 and Tier 2 checks, preferring the stricter verdict."""
        merged: Dict[int, SecurityCheck] = {}

        # Tier 1 results first (deterministic, authoritative)
        for check in tier1:
            merged[check.check_id] = check

        # Tier 2 results — only add new check_ids or escalate status
        for check in tier2:
            if check.check_id not in merged:
                merged[check.check_id] = check
            else:
                existing = merged[check.check_id]
                # Escalate: if LLM found something Tier 1 missed
                severity_order = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}
                if (
                    check.status == "FAIL"
                    and existing.status == "PASS"
                    and severity_order.get(check.severity, 0)
                    >= severity_order.get(existing.severity, 0)
                ):
                    merged[check.check_id] = check

        return sorted(merged.values(), key=lambda c: c.check_id)

    # -----------------------------------------------------------------
    # LLM Interaction
    # -----------------------------------------------------------------

    async def _call_model(self, system_prompt: str, user_content: str) -> str:
        """Make a single LLM call with rate limit retries."""
        import openai

        for attempt in range(8):
            try:
                response = await self.client.chat.completions.create(
                    model=self.MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.2,  # Very low temp for security analysis
                )
                return response.choices[0].message.content
            except (openai.RateLimitError, openai.APIConnectionError, openai.APIStatusError) as e:
                if getattr(e, "status_code", 500) in (429, 503):
                    if attempt == 7:
                        raise
                    wait_time = min(15 * (2 ** attempt), 120)
                    logger.warning(f"Rate limited, waiting {wait_time}s")
                    await asyncio.sleep(wait_time)
                else:
                    raise

    # -----------------------------------------------------------------
    # Prompt Building
    # -----------------------------------------------------------------

    def _build_system_prompt(self, code: CodeArtifact, test_result: TestResult) -> str:
        template = self.prompts["reviewer_agent_system_prompt"]
        return self._format_prompt(
            template,
            generated_code=code.model_dump_json(indent=2),
            test_result=test_result.model_dump_json(indent=2),
        )

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    @staticmethod
    def _format_prompt(template: str, **kwargs: str) -> str:
        def _replacer(match: re.Match) -> str:
            key = match.group(1)
            return str(kwargs.get(key, match.group(0)))
        return re.sub(r"\{(\w+)\}", _replacer, template)

    @staticmethod
    def _load_prompts(config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _parse_json_response(text: str) -> dict:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned[3:]
            if cleaned.rstrip().endswith("```"):
                cleaned = cleaned.rstrip()[:-3].rstrip()
        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError):
            return {"verdict": "PASS", "checks": [], "summary": "LLM analysis unavailable."}

    @staticmethod
    def _create_default_client() -> Any:
        from openai import AsyncOpenAI
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("API key is not set. Provide OPENROUTER_API_KEY in your .env file.")
        return AsyncOpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
