import logging

import pytest
from loguru import logger as loguru_logger

from voiceagent_engine.config.logging import configure_logging, level_number


@pytest.fixture(autouse=True)
def restore_logging():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    loguru_logger.remove()


def test_info_goes_to_stdout_and_warning_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info")
    logging.getLogger("engine").info("started")
    logging.getLogger("engine").warning("slow model")
    loguru_logger.info("pipecat banner")
    loguru_logger.error("pipecat failure")

    out, err = capsys.readouterr()
    assert "started" in out and "pipecat banner" in out
    assert "started" not in err and "pipecat banner" not in err
    assert "slow model" in err and "pipecat failure" in err
    assert "slow model" not in out and "pipecat failure" not in out


def test_uvicorn_server_lines_do_not_read_as_errors(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    logging.getLogger("uvicorn.error").info("Started server process")
    out, _ = capsys.readouterr()
    assert "INFO uvicorn: Started server process" in out


def test_level_threshold_applies_to_loguru(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")
    loguru_logger.debug("sctp detail")
    out, err = capsys.readouterr()
    assert "sctp detail" not in out + err


def test_unknown_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="verbose"):
        level_number("verbose")
