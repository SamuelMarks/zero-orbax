#!/usr/bin/env bash
set -euo pipefail

export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
GRIFFE_GIT_REPO="git+https://github.com/SamuelMarks/griffe.git@rest"

_is_ready_venv() {
  local venv_dir="$1"
  [ -x "$venv_dir/bin/python3" ] || return 1
  if [ -f "$venv_dir/.ready_v01213_jax0122" ]; then
    [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
    return 0
  fi
  "$venv_dir/bin/python3" -c '
import importlib.metadata as md
import sys
if sys.version_info < (3, 10):
    raise SystemExit(1)
import absl, interrogate, ml_ecosystem_snapshots, ml_switcheroo_compiler, ml_switcheroo_ir, ml_switcheroo_types, mypy, pydantic, pytest, zero_chex, zero_jax, zero_optax
if tuple(int(part) for part in md.version("zero-jax").split(".")[:3]) < (0, 12, 2):
    raise SystemExit(1)
' >/dev/null 2>&1 || return 1
  [ -x "$venv_dir/bin/ruff" ] || command -v ruff >/dev/null 2>&1 || return 1
  touch "$venv_dir/.ready_v01213_jax0122" 2>/dev/null || true
  return 0
}

_run_pip() {
  local py_exec="$1"
  local pip_exec="$2"
  local uv_exec="$3"
  shift 3
  if [ -n "$uv_exec" ]; then
    "$uv_exec" pip install --python "$py_exec" "$@"
  else
    "$pip_exec" install "$@"
  fi
}

_install_env_deps() {
  local py_exec="$1"
  local pip_exec="$2"
  local uv_exec="$3"
  shift 3

  _run_pip "$py_exec" "$pip_exec" "$uv_exec" "$@" -r "$REPO_ROOT/requirements-dev.txt"
  if [ -d "$REPO_ROOT/../griffe/packages/griffelib" ]; then
    _run_pip "$py_exec" "$pip_exec" "$uv_exec" "$@" --no-deps \
      -e "$REPO_ROOT/../griffe/packages/griffelib" \
      -e "$REPO_ROOT/../griffe/packages/griffecli" \
      -e "$REPO_ROOT/../griffe"
  else
    "$pip_exec" install "$@" --ignore-requires-python --no-deps \
      "griffelib @ ${GRIFFE_GIT_REPO}#subdirectory=packages/griffelib" \
      "griffecli @ ${GRIFFE_GIT_REPO}#subdirectory=packages/griffecli" \
      "griffe @ ${GRIFFE_GIT_REPO}"
  fi
}

_bootstrap_cache_venv() {
  local cache_venv="$1"
  local uv_bin=""
  if [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
  elif command -v uv >/dev/null 2>&1; then
    uv_bin="$(command -v uv)"
  fi

  if [ -n "$uv_bin" ]; then
    "$uv_bin" venv --seed --python 3.12 --clear "$cache_venv" >/dev/null
    _install_env_deps "$cache_venv/bin/python" "$cache_venv/bin/pip" "$uv_bin" --quiet
  else
    local py_bin=""
    for cand in python3.12 python3.11 python3.10 /opt/homebrew/bin/python3 python3; do
      if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        py_bin="$(command -v "$cand")"
        break
      fi
    done
    if [ -z "$py_bin" ]; then
      echo "Error: Python >= 3.10 is required to run zero-orbax hooks." >&2
      exit 1
    fi
    "$py_bin" -m venv "$cache_venv"
    "$cache_venv/bin/pip" install --quiet --upgrade pip
    _install_env_deps "$cache_venv/bin/python" "$cache_venv/bin/pip" "" --quiet
  fi
}

if [ "${1:-}" = "--exec" ]; then
  shift
  ACTIVE_VENV=""
  if _is_ready_venv "$REPO_ROOT/.venv"; then
    ACTIVE_VENV="$REPO_ROOT/.venv"
  else
    CACHE_BASE="${PRE_COMMIT_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/pre-commit}"
    mkdir -p "$CACHE_BASE"
    CACHE_VENV="$CACHE_BASE/zero-orbax-py312"
    LOCK_DIR="$CACHE_BASE/.zero-orbax-py312.lock"
    if ! _is_ready_venv "$CACHE_VENV"; then
      while ! mkdir "$LOCK_DIR" 2>/dev/null; do
        sleep 1
      done
      trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
      if ! _is_ready_venv "$CACHE_VENV"; then
        _bootstrap_cache_venv "$CACHE_VENV"
      fi
      rmdir "$LOCK_DIR" 2>/dev/null || true
      trap - EXIT
    fi
    ACTIVE_VENV="$CACHE_VENV"
  fi

  export PATH="$ACTIVE_VENV/bin:/opt/homebrew/bin:$HOME/.local/bin:$PATH"
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
  exec "$@"
fi

echo "Setting up local editable environment..."
pip uninstall -y zero-grain zero-flax ml-switcheroo >/dev/null 2>&1 || true
_install_env_deps "$(command -v python3 || command -v python)" "$(command -v pip)" ""
pip install --no-deps -e "$REPO_ROOT"
echo "Done!"
