#!/usr/bin/env bash
# Build the progress report PDF: figures and numbers from docs/runs/, then print
# docs/report/report.html with headless Chrome to reports/<name>.pdf.
#
# Usage: docs/report/build.sh [name]      (default name: road-pothole-seg-v1.0)
# Needs Google Chrome (or set CHROME=/path/to/chrome) and the repo's Python (PYTHON).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NAME="${1:-road-pothole-seg-v1.0}"
OUT="$ROOT/reports/$NAME.pdf"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON=python3
if [ -z "${CHROME:-}" ]; then
  for c in "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
           google-chrome google-chrome-stable chromium chromium-browser; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then CHROME="$c"; break; fi
  done
fi
[ -n "${CHROME:-}" ] || { echo "Chrome not found; set CHROME=/path/to/chrome" >&2; exit 1; }

"$PYTHON" "$ROOT/scripts/make_figures.py"

PAGE="file://$ROOT/docs/report/report.html"
FLAGS=(--headless --disable-gpu --allow-file-access-from-files --virtual-time-budget=5000)

# Fail if any number in the report has no value in numbers.js.
MISSING=$("$CHROME" "${FLAGS[@]}" --dump-dom "$PAGE" 2>/dev/null \
  | grep -o 'data-missing="[^"]*"' | head -1 | sed 's/data-missing="\(.*\)"/\1/')
if [ -n "$MISSING" ]; then
  echo "report.html uses numbers that numbers.js does not have: $MISSING" >&2
  exit 1
fi

mkdir -p "$ROOT/reports"
"$CHROME" "${FLAGS[@]}" --no-pdf-header-footer --print-to-pdf="$OUT" "$PAGE" 2>/dev/null
echo "wrote $OUT"
