#!/usr/bin/env bash
# Both dimensions now share one build command.
set -eu
cd "$(dirname "$0")/.."
"${PYTHON:-python}" -m flashtda.build_histogram
