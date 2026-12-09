# Image for hosting the engine (Railway, or any host that runs a container).
# Build: docker build -t voiceagent-engine .   Run: docker run --env-file .env -p 7860:7860 voiceagent-engine
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

RUN useradd --create-home --uid 1000 engine
USER engine

ENV PATH="/app/.venv/bin:$PATH" \
    VA_HOST=0.0.0.0
EXPOSE 7860

# Hosts such as Railway pick the port and pass it as PORT; VA_PORT applies otherwise.
CMD ["sh", "-c", "VA_PORT=${PORT:-${VA_PORT:-7860}} exec voiceagent-engine"]
