"""Command-line entrypoint (``uv run voiceagent-engine``).

Logging is configured before the app module is imported: Pipecat logs at import time.
"""

from pydantic import ValidationError

from voiceagent_engine.config.logging import configure_logging
from voiceagent_engine.config.settings import describe_validation_error, get_settings


def main() -> None:
    """Load settings, set up logging, then run the HTTP server."""
    try:
        settings = get_settings()
    except ValidationError as e:
        # Pydantic's default message echoes every input value, secrets included.
        raise SystemExit(f"Configuration error: {describe_validation_error(e)}") from None
    try:
        configure_logging(settings.log_level)
    except ValueError as e:
        raise SystemExit(f"Configuration error: VA_LOG_LEVEL: {e}") from None

    from voiceagent_engine.app import serve  # noqa: PLC0415 (after logging, see module docstring)

    serve(settings)
