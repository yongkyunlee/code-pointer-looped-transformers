#!/bin/sh
# Rebuild the registered analysis from raw rows.
set -eu
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
archive=highlighter-answers-results.zip
"$python_bin" -B build_corpus.py --check
"$python_bin" -B audit.py "$archive"
