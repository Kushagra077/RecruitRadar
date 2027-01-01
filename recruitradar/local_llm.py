"""Models on your own machine: ``local/<name>`` through an OpenAI-compatible llama-server.

CrewAI asks for structured output by forcing a tool call. llama-server ignores that
request, and a small model then rambles past the answer. It does enforce a JSON schema, so
this provider sends the tool's schema as the response format and hands the reply back as
the tool call CrewAI expects.
"""

from __future__ import annotations

from typing import Any

import httpx
import litellm
from litellm import ModelResponse
from litellm.llms.custom_llm import CustomLLM, CustomLLMError

from .config import LOCAL_BASE_URL, SCORING_TEMPERATURE

# Real replies are under 2,000 tokens. A small model can loop, and repeating the call at
# temperature 0 repeats the loop, so cut it off instead of waiting for the timeout.
MAX_REPLY_TOKENS = 3000


class LocalLLM(CustomLLM):
    def completion(
        self, model: str, messages: list, optional_params: dict, timeout: Any = None, **_: Any
    ) -> ModelResponse:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": optional_params.get("temperature", SCORING_TEMPERATURE),
            "max_tokens": MAX_REPLY_TOKENS,
        }
        tools = optional_params.get("tools")
        if tools:
            tool = tools[0]["function"]
            schema = {"name": tool["name"], "schema": tool["parameters"]}
            body["response_format"] = {"type": "json_schema", "json_schema": schema}
        try:
            reply = httpx.post(f"{LOCAL_BASE_URL}/chat/completions", json=body, timeout=timeout)
            reply.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise CustomLLMError(e.response.status_code, e.response.text[:500]) from e
        except httpx.HTTPError as e:
            message = f"No answer from the local model at {LOCAL_BASE_URL}: {type(e).__name__}"
            raise CustomLLMError(503, message) from e

        data = reply.json()
        if tools:
            message = data["choices"][0]["message"]
            call = {"name": tool["name"], "arguments": message["content"]}
            message.update(content=None, tool_calls=[{"id": "local", "type": "function", "function": call}])
        return ModelResponse(**data)


def register() -> None:
    if not any(p["provider"] == "local" for p in litellm.custom_provider_map):
        litellm.custom_provider_map.append({"provider": "local", "custom_handler": LocalLLM()})
        litellm.utils.custom_llm_setup()
