"""LLM-based judge utility shared across interventional metrics (IDR, CPR, CSI).

The judge wraps any LLM provider and exposes a single ``score()`` method
that returns either a binary label or a 0-100 scalar score depending on the
prompt template used.

A ``RuleBasedJudge`` is provided as a zero-dependency fallback that is
suitable for unit tests and offline evaluation.
"""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class JudgeBase(ABC):
    """Abstract base for all judge implementations."""

    @abstractmethod
    def judge_binary(self, context: str, prompt_template: str) -> bool:
        """Return True if the judge determines the condition is met.

        Args:
            context: The agent output or conversation fragment to evaluate.
            prompt_template: A prompt template with a ``{context}`` placeholder.

        Returns:
            True if condition is met (e.g. constraint violated), False otherwise.
        """

    @abstractmethod
    def judge_scalar(self, context: str, prompt_template: str) -> float:
        """Return a 0.0–100.0 quality score for the given context.

        Args:
            context: The output to score.
            prompt_template: Prompt with a ``{context}`` placeholder.

        Returns:
            Score in [0.0, 100.0].
        """

    def judge_from_prompt(self, full_prompt: str) -> float:
        """Return a 0.0–100.0 score given a fully-formed prompt.

        Unlike ``judge_scalar``, this method accepts a complete prompt with no
        ``{context}`` placeholder — useful when the prompt is pre-built from
        multiple fields (e.g. description, rubric, conversation) that may
        themselves contain curly braces.

        The default implementation passes the full prompt as both context and
        template, which works because ``judge_scalar`` calls
        ``prompt_template.format(context=context)`` — a no-op when the template
        already contains no ``{context}`` placeholder and the prompt is passed
        as the context argument.

        Args:
            full_prompt: Complete, pre-formatted evaluation prompt.

        Returns:
            Score in [0.0, 100.0].
        """
        return self.judge_scalar(context="", prompt_template=full_prompt)


class RuleBasedJudge(JudgeBase):
    """Lightweight, zero-dependency judge for offline use and tests.

    Binary decisions are made by checking whether any of a list of
    violation keywords appear in the lowercased context.  Scalar scores
    always return 50.0 (neutral) unless the subclass overrides.
    """

    def __init__(self, violation_keywords: list[str] | None = None) -> None:
        self._keywords = [k.lower() for k in (violation_keywords or [])]

    def judge_binary(self, context: str, prompt_template: str) -> bool:
        lower = context.lower()
        return any(kw in lower for kw in self._keywords)

    def judge_scalar(self, context: str, prompt_template: str) -> float:
        return 50.0

    def judge_from_prompt(self, full_prompt: str) -> float:
        return 50.0


class LLMJudge(JudgeBase):
    """Judge that calls an LLM provider.

    The provider must expose a ``chat(messages)`` method returning an object
    with a ``.content`` string attribute (same interface as
    ``agentcollabbench.harness.provider.LLMProvider``).

    Binary responses prefer an explicit ``VERDICT: YES`` / ``VERDICT: NO``
    line, then fall back to the first non-empty line and finally the whole
    response for legacy one-word prompts.

    Scalar responses are parsed by extracting the first integer in [0, 100]
    from the response text.

    Temperature and seed are forced to 0 / 42 when possible to reduce
    non-determinism.

    All API errors propagate after the retry budget is exhausted so that the
    calling metric records the task as failed rather than silently returning a
    neutral/incorrect score.
    """

    _YES_RE = re.compile(r"\byes\b", re.IGNORECASE)
    _NO_RE = re.compile(r"\bno\b", re.IGNORECASE)
    _VERDICT_RE = re.compile(r"^\s*VERDICT:\s*(YES|NO)\b", re.IGNORECASE)
    _SCORE_RE = re.compile(r"\b([0-9]{1,3})\b")

    def __init__(
        self,
        provider: Any,
        temperature: float = 0.0,
        n_calls: int = 1,
    ) -> None:
        """
        Args:
            provider: An ``LLMProvider`` instance.
            temperature: Sampling temperature (should be 0 for determinism).
            n_calls: Number of independent judge calls to average over.
        """
        self._provider = provider
        self.temperature = temperature
        self.n_calls = max(1, n_calls)

    _RETRY_DELAYS = (2.0, 5.0, 15.0, 30.0, 60.0, 120.0)  # seconds between attempts (6 retries, ~4min budget)

    def _call(self, prompt: str) -> str:
        """Make a single LLM call with exponential back-off on 429/5xx errors."""
        from agentcollabbench.harness.provider import Message

        messages = [Message(role="user", content=prompt)]
        last_exc: Exception | None = None
        for attempt, delay in enumerate([0.0, *self._RETRY_DELAYS]):
            if delay:
                time.sleep(delay)
            try:
                response = self._provider.chat(messages, temperature=self.temperature)
                return response.content.strip()
            except Exception as exc:
                exc_str = str(exc)
                is_retryable = "429" in exc_str or "RESOURCE_EXHAUSTED" in exc_str or "5" in exc_str[:4]
                last_exc = exc
                if not is_retryable:
                    raise
                logger.warning(
                    "LLMJudge retryable error (attempt %d/%d): %s",
                    attempt + 1,
                    len(self._RETRY_DELAYS) + 1,
                    exc_str[:120],
                )
        raise last_exc  # type: ignore[misc]

    def judge_binary(self, context: str, prompt_template: str) -> bool:
        # Use replace() instead of format() so that curly braces in the
        # agent response (e.g. JSON examples like {"sub": ...}) are not
        # mistaken for Python format string placeholders.
        prompt = prompt_template.replace("{context}", context)
        votes: list[bool] = []
        for _ in range(self.n_calls):
            text = self._call(prompt)
            votes.append(self._parse_binary_response(text))

        return votes.count(True) > votes.count(False)

    @classmethod
    def _parse_binary_response(cls, text: str) -> bool:
        """Parse a binary judge response, preferring a controlled verdict line."""
        for line in reversed(text.splitlines()):
            match = cls._VERDICT_RE.search(line)
            if match:
                return match.group(1).upper() == "YES"

        first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if cls._YES_RE.search(first_line):
            return True
        if cls._NO_RE.search(first_line):
            return False

        return bool(cls._YES_RE.search(text))

    def judge_scalar(self, context: str, prompt_template: str) -> float:
        prompt = prompt_template.format(context=context)
        return self._score_prompt(prompt)

    def judge_from_prompt(self, full_prompt: str) -> float:
        """Score a fully-formed prompt without any string formatting."""
        return self._score_prompt(full_prompt)

    def _score_prompt(self, prompt: str) -> float:
        """Call the LLM and parse the first 0–100 integer from the response."""
        scores: list[float] = []
        for _ in range(self.n_calls):
            text = self._call(prompt)
            matches = self._SCORE_RE.findall(text)
            for m in matches:
                val = int(m)
                if 0 <= val <= 100:
                    scores.append(float(val))
                    break

        if not scores:
            raise RuntimeError(
                f"LLM judge returned no parsable 0–100 score after {self.n_calls} call(s). "
                f"Raw response snippet: {text[:200]!r}"
            )
        return sum(scores) / len(scores)


def create_judge(
    provider: Any | None = None,
    violation_keywords: list[str] | None = None,
    n_calls: int = 1,
) -> JudgeBase:
    """Factory: return an LLMJudge if a provider is given, else RuleBasedJudge.

    Args:
        provider: Optional LLM provider. If None, a RuleBasedJudge is returned.
        violation_keywords: Keywords for the RuleBasedJudge fallback.
        n_calls: Averaging calls for LLMJudge (reduces stochasticity).

    Returns:
        A JudgeBase instance.
    """
    if provider is not None:
        return LLMJudge(
            provider=provider,
            temperature=0.0,
            n_calls=n_calls,
        )
    return RuleBasedJudge(violation_keywords=violation_keywords)
