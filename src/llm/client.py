from __future__ import annotations

import json
from typing import Protocol, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from src.config import LLMSettings

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str, response_model: type[T]) -> T:
        ...


class JSONResponseError(RuntimeError):
    pass


class OpenAICompatibleClient:
    def __init__(self, settings: LLMSettings):
        self.settings = settings
        self.client = OpenAI(api_key=settings.api_key, base_url=settings.base_url)

    def complete_json(self, system_prompt: str, user_prompt: str, response_model: type[T]) -> T:
        content = self._chat(system_prompt, user_prompt)
        last_error: Exception | None = None

        for attempt in range(self.settings.json_repair_attempts + 1):
            try:
                payload = _loads_json_object(content)
                return response_model.model_validate(payload)
            except (json.JSONDecodeError, ValidationError, TypeError) as exc:
                last_error = exc
                if attempt >= self.settings.json_repair_attempts:
                    break
                content = self._repair_json(content, response_model, exc)

        raise JSONResponseError(
            f"LLM response could not be parsed as {response_model.__name__}: {last_error}"
        )

    def _chat(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or ""

    def _repair_json(self, content: str, response_model: type[T], error: Exception) -> str:
        schema = response_model.model_json_schema()
        repair_prompt = (
            "Repair the following response so it is strict JSON matching the schema. "
            "Do not add commentary. Return only the JSON object.\n\n"
            f"Schema:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"Validation error:\n{error}\n\n"
            f"Original response:\n{content}"
        )
        return self._chat("You repair invalid JSON for a typed financial workflow.", repair_prompt)


def _loads_json_object(content: str) -> dict:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    payload = json.loads(stripped)
    if not isinstance(payload, dict):
        raise TypeError("Expected a JSON object at top level.")
    return payload

