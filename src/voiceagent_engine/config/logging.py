"""Process-wide log setup: routine lines to stdout, warnings and errors to stderr.

Hosts such as Railway mark every stderr line as an error, so INFO and DEBUG must not go there.
"""

import logging
import sys

from loguru import logger as loguru_logger

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class _BelowWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno < logging.WARNING


class _ShowAsUvicorn(logging.Filter):
    # uvicorn logs its routine server lines (startup, shutdown) under "uvicorn.error".
    def filter(self, record: logging.LogRecord) -> bool:
        record.name = "uvicorn"
        return True


def level_number(level: str) -> int:
    """Numeric value of a level name such as ``info``; raises ValueError for unknown names."""
    number = logging.getLevelNamesMapping().get(level.upper())
    if number is None:
        raise ValueError(f"unknown log level {level!r}")
    return number


def configure_logging(level: str) -> None:
    """Route stdlib logging (ours and uvicorn's) and Pipecat's loguru by severity.

    Below WARNING goes to stdout, WARNING and above to stderr.
    """
    threshold = level_number(level)

    to_stdout = logging.StreamHandler(sys.stdout)
    to_stdout.addFilter(_BelowWarning())
    to_stderr = logging.StreamHandler(sys.stderr)
    to_stderr.setLevel(logging.WARNING)
    formatter = logging.Formatter(LOG_FORMAT)
    for handler in (to_stdout, to_stderr):
        handler.setFormatter(formatter)
    logging.basicConfig(level=threshold, handlers=[to_stdout, to_stderr], force=True)
    uvicorn_logger = logging.getLogger("uvicorn.error")
    if not any(isinstance(f, _ShowAsUvicorn) for f in uvicorn_logger.filters):
        uvicorn_logger.addFilter(_ShowAsUvicorn())

    # Pipecat logs through loguru, whose default sink is stderr at DEBUG.
    loguru_logger.remove()
    loguru_logger.add(
        sys.stdout,
        level=threshold,
        filter=lambda record: record["level"].no < logging.WARNING,
    )
    loguru_logger.add(sys.stderr, level=max(threshold, logging.WARNING))
