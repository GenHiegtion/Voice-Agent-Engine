#!/usr/bin/env bash
# Run every project check (lockfile, lint, format, tests), then remove the cache
# directories they would leave in the project.
#
# Usage:
#   scripts/check.sh            check only (read-only), unit tests only
#   scripts/check.sh --fix      apply ruff lint fixes and formatting first
#   scripts/check.sh --all      also run tests marked @pytest.mark.integration
#   scripts/check.sh --fix --all
#
# Exit code is non-zero if any step fails. All steps run even after a failure, and
# the cleanup runs no matter how the script exits (failure, Ctrl+C, ...).

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

FIX=0
ALL_TESTS=0
for arg in "$@"; do
    case "$arg" in
        --fix) FIX=1 ;;
        --all) ALL_TESTS=1 ;;
        -h | --help)
            sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $arg (see --help)" >&2
            exit 2
            ;;
    esac
done

if ! command -v uv > /dev/null 2>&1; then
    echo "uv is required: https://docs.astral.sh/uv/" >&2
    exit 1
fi

# Keep tool caches out of the project while the checks run.
export PYTHONDONTWRITEBYTECODE=1
export RUFF_NO_CACHE=true

cleanup() {
    # Caches created by these tools (or by earlier manual runs). .venv is kept:
    # it is the project environment, not a cache.
    find "$ROOT" -path "$ROOT/.venv" -prune -o -path "$ROOT/.git" -prune -o \
        \( -type d \( -name "__pycache__" -o -name ".pytest_cache" -o -name ".ruff_cache" \
        -o -name ".mypy_cache" -o -name "htmlcov" -o -name "*.egg-info" \) -print0 \) \
        | xargs -0 rm -rf
    find "$ROOT" -path "$ROOT/.venv" -prune -o -path "$ROOT/.git" -prune -o \
        \( -type f \( -name "*.py[co]" -o -name ".coverage" -o -name ".coverage.*" \) -print0 \) \
        | xargs -0 rm -f
    rm -rf "$ROOT/build" "$ROOT/dist"
}
trap cleanup EXIT

FAILED=()

step() {
    local name="$1"
    shift
    printf '\n\033[1m==> %s\033[0m\n' "$name"
    if "$@"; then
        printf '\033[32m    ok\033[0m\n'
    else
        printf '\033[31m    FAILED\033[0m\n'
        FAILED+=("$name")
    fi
}

step "Lockfile is up to date" uv lock --check

if [[ $FIX -eq 1 ]]; then
    step "Ruff lint (with fixes)" uv run --locked ruff check --fix .
    step "Ruff format" uv run --locked ruff format .
else
    step "Ruff lint" uv run --locked ruff check .
    step "Ruff format check" uv run --locked ruff format --check .
fi

if [[ $ALL_TESTS -eq 1 ]]; then
    step "Tests (all)" uv run --locked pytest
else
    step "Tests (unit, without integration)" uv run --locked pytest -m "not integration"
fi

echo
if [[ ${#FAILED[@]} -eq 0 ]]; then
    printf '\033[32mAll checks passed.\033[0m\n'
    exit 0
fi
printf '\033[31m%d check(s) failed:\033[0m\n' "${#FAILED[@]}"
printf '  - %s\n' "${FAILED[@]}"
exit 1
