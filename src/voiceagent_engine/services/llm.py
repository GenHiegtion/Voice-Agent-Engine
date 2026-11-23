"""LLM service for the Teacher persona, pointed at the team's gateway on Railway.

The gateway must be OpenAI-compatible and support tool calling (Pipecat Flows).
A Railway service with sleeping enabled can be slow or fail on its first request,
hence the retry on timeout (the OpenAI client also retries connection errors).
"""

from pipecat.services.openai.llm import OpenAILLMService

from voiceagent_engine.config.settings import ConfigError, Settings


def create_llm(settings: Settings) -> OpenAILLMService:
    """Build the LLM service from settings (VA_LLM_BASE_URL, VA_LLM_API_KEY, VA_LLM_MODEL)."""
    if not settings.llm_base_url:
        raise ConfigError("VA_LLM_BASE_URL is not set; the LLM gateway is required")
    if settings.llm_api_key is None:
        raise ConfigError(
            "VA_LLM_API_KEY is not set (use any placeholder if the gateway does not check keys)"
        )
    return OpenAILLMService(
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        retry_timeout_secs=settings.llm_request_timeout_s,
        retry_on_timeout=settings.llm_retry_on_timeout,
    )
