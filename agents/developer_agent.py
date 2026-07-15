"""
agents/developer_agent.py
=========================
Developer Agent — Generates production-quality Python code from
structured specifications using Gemini.

Supports retry iterations where it receives test/review feedback
and fixes only the identified issues.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from typing import Any, Optional

import yaml

from memory.project_state import CodeArtifact, RefinedSpec

logger = logging.getLogger(__name__)


class DeveloperAgentError(Exception):
    """Raised when the Developer Agent fails to produce valid code."""
    pass


class DeveloperAgent:
    """
    Generates Python code from a structured specification.

    On retry iterations, receives previous code + failure feedback
    to make targeted fixes.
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

    async def generate_code(
        self,
        spec: RefinedSpec,
        iteration: int = 1,
        max_iterations: int = 3,
        previous_code: Optional[CodeArtifact] = None,
        test_feedback: str = "N/A",
        review_feedback: str = "N/A",
    ) -> CodeArtifact:
        """Generate Python code from a specification.

        Args:
            spec: The refined technical specification.
            iteration: Current iteration number (1-indexed).
            max_iterations: Maximum allowed iterations.
            previous_code: Previous code artifact (for retries).
            test_feedback: Test failure details (for retries).
            review_feedback: Review failure details (for retries).

        Returns:
            A validated CodeArtifact model.

        Raises:
            DeveloperAgentError: If the model output cannot be parsed.
        """
        is_retry = iteration > 1 and previous_code is not None

        if is_retry:
            system_prompt = self._build_retry_prompt(
                spec=spec,
                previous_code=previous_code,
                test_feedback=test_feedback,
                review_feedback=review_feedback,
            )
            user_msg = (
                f"Fix the issues identified in the feedback. "
                f"This is retry iteration {iteration} of {max_iterations}."
            )
        else:
            system_prompt = self._build_system_prompt(
                spec=spec,
                iteration=iteration,
                max_iterations=max_iterations,
            )
            user_msg = (
                f"Generate Python code that implements this specification. "
                f"Iteration {iteration} of {max_iterations}."
            )

        response_text = await self._call_model(
            system_prompt=system_prompt,
            user_content=user_msg,
        )

        parsed = self._parse_json_response(response_text)

        # Validate and convert to CodeArtifact
        try:
            code = CodeArtifact(**parsed)
        except Exception as e:
            raise DeveloperAgentError(
                f"Developer Agent output failed validation: {e}\n"
                f"Raw output: {response_text[:500]}"
            )

        # Validate that files are not empty
        if not code.files:
            raise DeveloperAgentError("Developer Agent returned no files.")

        if code.entry_point not in code.files:
            raise DeveloperAgentError(
                f"Entry point '{code.entry_point}' not found in generated files: "
                f"{list(code.files.keys())}"
            )

        logger.info(
            f"Developer Agent generated {len(code.files)} file(s) "
            f"(iteration {iteration}): {list(code.files.keys())}"
        )
        return code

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
                    temperature=0.3,  # Lower temp for code generation
                )
                return response.choices[0].message.content
            except (openai.RateLimitError, openai.APIConnectionError, openai.APIStatusError) as e:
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

    def _build_system_prompt(
        self,
        spec: RefinedSpec,
        iteration: int,
        max_iterations: int,
    ) -> str:
        """Format the Developer Agent system prompt for initial generation."""
        template = self.prompts["developer_agent_system_prompt"]
        return self._format_prompt(
            template,
            refined_spec=spec.model_dump_json(indent=2),
            iteration_number=str(iteration),
            max_iterations=str(max_iterations),
            test_feedback="N/A (first iteration)",
            review_feedback="N/A (first iteration)",
        )

    def _build_retry_prompt(
        self,
        spec: RefinedSpec,
        previous_code: CodeArtifact,
        test_feedback: str,
        review_feedback: str,
    ) -> str:
        """Format the Developer Agent retry prompt."""
        template = self.prompts["developer_retry_system_prompt"]
        return self._format_prompt(
            template,
            refined_spec=spec.model_dump_json(indent=2),
            generated_code=previous_code.model_dump_json(indent=2),
            test_feedback=test_feedback,
            review_feedback=review_feedback,
        )

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    @staticmethod
    def _format_prompt(template: str, **kwargs: str) -> str:
        """Safely format a prompt template."""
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
        """Parse a JSON response, handling markdown code fences."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned[3:]
            if cleaned.rstrip().endswith("```"):
                cleaned = cleaned.rstrip()[:-3].rstrip()
        try:
            return json.loads(cleaned)
        except (json.JSONDecodeError, ValueError) as e:
            raise DeveloperAgentError(
                f"Developer Agent returned invalid JSON: {e}\n"
                f"Raw response: {text[:500]}"
            )

    @staticmethod
    def _create_default_client() -> Any:
        from openai import AsyncOpenAI
        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "API key is not set. "
                "Provide OPENROUTER_API_KEY in your .env file."
            )
        return AsyncOpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
