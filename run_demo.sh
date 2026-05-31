#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-class}"
shift || true

case "$MODE" in
  quick)
    uv run python roofline_demo.py --quick "$@"
    ;;
  class)
    uv run python roofline_demo.py "$@"
    ;;
  *)
    echo "Usage: ./run_demo.sh [quick|class] [extra roofline_demo.py options]" >&2
    echo "Examples:" >&2
    echo "  ./run_demo.sh quick" >&2
    echo "  ./run_demo.sh class --repeats 5" >&2
    exit 2
    ;;
esac
