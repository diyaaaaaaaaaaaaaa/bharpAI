"""
Test helpers for the live test tool (B1). No network: every "Gemini" here is a script.

  FakeClock       time that only moves when something sleeps (or the test moves it)
  reply(...)      a real GenerateContentResponse (text and/or one function call, with token counts)
  ScriptedClient  a client whose models.generate_content plays back a list of outcomes
"""
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

from google.genai import types

FAKE_KEY = "AIzaSyFAKE-KEY-for-tests-0123456789abcdef"


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, start: datetime):
        self.current = start
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.current += timedelta(seconds=seconds)

    def advance(self, **kwargs: float) -> None:
        self.current += timedelta(**kwargs)


def reply(
    text: str = "", call: tuple[str, dict] | None = None, tokens: tuple[int, int] = (100, 20)
) -> types.GenerateContentResponse:
    parts: list[types.Part] = []
    if text:
        parts.append(types.Part(text=text))
    if call:
        parts.append(types.Part.from_function_call(name=call[0], args=call[1]))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=tokens[0], candidates_token_count=tokens[1], total_token_count=sum(tokens)
        ),
    )


HANG = "hang"        # an outcome: the call does not come back within the (shortened) timeout


class ScriptedModels:
    def __init__(self, outcomes: list[Any], default: Any = None):
        self.outcomes = list(outcomes)
        self.default = default
        self.models_used: list[str] = []
        self.configs: list[Any] = []
        self.requests: list[Any] = []          # the `contents` of every request, to check what the model was shown
        self.calls = 0

    def generate_content(self, model: str, contents: Any, config: Any) -> Any:
        self.calls += 1
        self.models_used.append(model)
        self.configs.append(config)
        self.requests.append(contents)
        outcome = self.outcomes.pop(0) if self.outcomes else self.default
        if outcome is None:
            raise AssertionError("the fake ran out of scripted outcomes")
        if outcome == HANG:
            threading.Event().wait(0.4)
            raise RuntimeError("hung call finally ended")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class ScriptedClient:
    def __init__(self, outcomes: list[Any], default: Any = None):
        self.models = ScriptedModels(outcomes, default)

    @property
    def calls(self) -> int:
        return self.models.calls


def namespace(**kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


DAILY_LIMIT_ERROR = Exception(
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota', "
    "'status': 'RESOURCE_EXHAUSTED', 'details': [{'violations': [{'quotaMetric': "
    "'generativelanguage.googleapis.com/generate_content_free_tier_requests', "
    "'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}, {'retryDelay': '32s'}]}}"
)
PER_MINUTE_ERROR = Exception(
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED', 'details': "
    "[{'violations': [{'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}]}, "
    "{'retryDelay': '20s'}]}}"
)
UNCLASSIFIED_429 = Exception("429 RESOURCE_EXHAUSTED. Quota exceeded.")
OVERLOADED_503 = Exception("503 UNAVAILABLE. The model is overloaded. Please try again later.")
