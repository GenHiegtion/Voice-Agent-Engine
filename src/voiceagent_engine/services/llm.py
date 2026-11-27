"""LLM service for the Teacher persona: Gemini by default, via its OpenAI-compatible API.

Any endpoint works if it is OpenAI-compatible and supports tool calling (Pipecat
Flows). The retry on timeout covers a slow first request (the OpenAI client also
retries connection errors).
"""

from typing import Any

from pipecat.services.openai.llm import OpenAILLMService

from voiceagent_engine.config.settings import ConfigError, Settings

# Gemini rejects a request whose messages are all system/developer instructions
# ("contents is not specified"), which is exactly the greeting turn of a lesson.
SESSION_START_USER_MESSAGE = "(The learner has joined.)"
CONVERSATION_ROLES = frozenset({"user", "assistant", "tool"})


def ensure_conversation_message(messages: list[Any]) -> list[Any]:
    """Append a neutral user turn when no message is user/assistant/tool."""
    if any(_role(m) in CONVERSATION_ROLES for m in messages):
        return messages
    return [*messages, {"role": "user", "content": SESSION_START_USER_MESSAGE}]


def _role(message: Any) -> str | None:
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


class ToolCallIndexFixer:
    """Wrap a chat-completion stream and fill in missing ``tool_calls[].index``.

    Gemini's OpenAI-compatible stream sends each tool call whole but with
    ``index=None``; Pipecat compares the index to a counter starting at 0, so it
    would record an extra call with an empty name and the next request fails (400).
    A new tool call id starts the next index; fragments without an id keep it.
    """

    def __init__(self, stream: Any):
        """Wrap ``stream`` (an openai AsyncStream)."""
        self._stream = stream

    def __aiter__(self) -> Any:
        """Iterate the fixed chunks."""
        return self._chunks()

    async def _chunks(self) -> Any:
        index = 0
        last_id: str | None = None
        async for chunk in self._stream:
            for choice in chunk.choices or []:
                for call in (choice.delta.tool_calls if choice.delta else None) or []:
                    if call.index is not None:
                        continue
                    if call.id and last_id is not None and call.id != last_id:
                        index += 1
                    if call.id:
                        last_id = call.id
                    call.index = index
            yield chunk

    async def close(self) -> None:
        """Release the HTTP response."""
        await self._stream.close()


class TeacherLLMService(OpenAILLMService):
    """OpenAILLMService that keeps every request and stream acceptable to Gemini."""

    async def get_chat_completions(self, context: Any) -> Any:
        """Stream completions with tool-call indexes filled in."""
        return ToolCallIndexFixer(await super().get_chat_completions(context))

    def build_chat_completion_params(self, params_from_context: Any) -> dict:
        """Add a user turn to instruction-only requests (the request only, not the context)."""
        params = super().build_chat_completion_params(params_from_context)
        if "messages" in params:
            params["messages"] = ensure_conversation_message(list(params["messages"]))
        return params


def create_llm(settings: Settings) -> OpenAILLMService:
    """Build the LLM service from settings (VA_LLM_BASE_URL, VA_LLM_API_KEY, VA_LLM_MODEL)."""
    if not settings.llm_base_url:
        raise ConfigError("VA_LLM_BASE_URL is empty; the LLM endpoint is required")
    if settings.llm_api_key is None:
        raise ConfigError("VA_LLM_API_KEY is not set (the Gemini API key)")
    return TeacherLLMService(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        retry_timeout_secs=settings.llm_request_timeout_s,
        retry_on_timeout=settings.llm_retry_on_timeout,
    )
