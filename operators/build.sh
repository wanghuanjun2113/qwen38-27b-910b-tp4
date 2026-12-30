#!/usr/bin/env bash
# Build only the native and Triton operators, without installing the engine.
set -euo pipefail
exec bash "$(dirname "$0")/build/compile.sh" "$@"
