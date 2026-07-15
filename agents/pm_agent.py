"""
agents/pm_agent.py
==================
PM Agent — Refines raw natural language prompts into structured
technical specifications using Gemini.

Architecture:
    1. Load zero-trust prompt from config/prompts.yaml.
    2. Call Gemini to transform the raw prompt into a RefinedSpec.
    3. Parse and validate the JSON output.
    4. Return a RefinedSpec Pydantic model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Optional

import yaml

from memory.project_state import RefinedSpec

logger = logging.getLogger(__name__)


class PMAgentError(Exception):
    """Raised when the PM Agent fails to produce a valid specification."""
    pass


class PromptRejectedError(PMAgentError):
    """Raised when the PM Agent rejects a prompt as unsafe or invalid."""
    pass


class PMAgent:
    """
    Refines raw user prompts into structured technical specifications.

    Uses Gemini to parse intent, disambiguate requirements, define
    test cases, and propose file structures.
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

    async def refine_prompt(self, raw_prompt: str) -> RefinedSpec:
        """Transform a raw user prompt into a structured specification.

        Args:
            raw_prompt: The natural language prompt from the user.

        Returns:
            A validated RefinedSpec model.

        Raises:
            PromptRejectedError: If the prompt is rejected as unsafe.
            PMAgentError: If the model output cannot be parsed.
        """
        system_prompt = self._build_system_prompt(raw_prompt)

        response_text = await self._call_model(
            system_prompt=system_prompt,
            user_content=f"Refine the following prompt into a technical specification:\n\n{raw_prompt}",
        )

        parsed = self._parse_json_response(response_text)

        # Check for rejection
        if parsed.get("verdict") == "REJECTED":
            raise PromptRejectedError(
                f"Prompt rejected by PM Agent: {parsed.get('reason', 'No reason given')}"
            )

        # Validate and convert to RefinedSpec
        try:
            spec = RefinedSpec(**parsed)
        except Exception as e:
            raise PMAgentError(
                f"PM Agent output failed validation: {e}\n"
                f"Raw output: {response_text[:500]}"
            )

        logger.info(f"PM Agent refined prompt into spec: {spec.title}")
        return spec

    # -----------------------------------------------------------------
    # LLM Interaction
    # -----------------------------------------------------------------

    async def _call_model(self, system_prompt: str, user_content: str) -> str:
        """Make a single LLM call and return the text response.

        Includes retry logic for rate limits (429/503).
        """
        import openai

        for attempt in range(8):
            try:
                response = await self.client.chat.completions.create(
                    model=self.MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content}
                    ],
                    temperature=0.4,  # Lower temp for structured output
                )
                return response.choices[0].message.content
            except (openai.RateLimitError, openai.APIConnectionError, openai.APIStatusError) as e:
                # 429 or 503 typically indicate rate limits/overload
                if getattr(e, "status_code", 500) in (429, 503):
                    if attempt == 7:
                        raise
                    wait_time = min(15 * (2 ** attempt), 120)
                    logger.warning(f"Rate limited, waiting {wait_time}s (attempt {attempt + 1}/8)")
                    await asyncio.sleep(wait_time)
                else:
                    raise

    # -----------------------------------------------------------------
    # Prompt Building
    # -----------------------------------------------------------------

    def _build_system_prompt(self, raw_prompt: str) -> str:
        """Format the PM Agent system prompt with the raw user prompt."""
        template = self.prompts["pm_agent_system_prompt"]
        return self._format_prompt(template, raw_prompt=raw_prompt)

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    @staticmethod
    def _format_prompt(template: str, **kwargs: str) -> str:
        """Safely format a prompt template.

        Uses regex to substitute only {variable_name} patterns,
        leaving JSON-style braces untouched.
        """
        def _replacer(match: re.Match) -> str:
            key = match.group(1)
            return str(kwargs.get(key, match.group(0)))

        return re.sub(r"\{(\w+)\}", _replacer, template)

    @staticmethod
    def _load_prompts(config_path: str) -> dict:
        """Load and parse the prompts YAML configuration file."""
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _parse_json_response(text: str) -> dict:
        """Parse a JSON response, handling markdown code fences."""
        cleaned = text.strip()

        # Strip markdown code fences if present
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned[3:]
            if cleaned.rstrip().endswith("```"):
                cleaned = cleaned.rstrip()[:-3].rstrip()

        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError) as e:
            raise PMAgentError(
                f"PM Agent returned invalid JSON: {e}\n"
                f"Raw response: {text[:500]}"
            )

    @staticmethod
    def _create_default_client() -> Any:
        """Create an openai.AsyncOpenAI Client targeting DeepSeek API."""
        from openai import AsyncOpenAI

        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "API key is not set. "
                "Provide OPENROUTER_API_KEY in your .env file."
            )
        return AsyncOpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
