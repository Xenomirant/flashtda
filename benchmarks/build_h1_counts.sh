#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
"${PYTHON:-python}" -m flashtda.build_histogram
