#!/bin/sh
# Rebuild the registered analysis, lookup sensitivity and all figures from raw rows.
set -eu
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3}"
archive=results/highlighter-answers-results.zip
"$python_bin" -B build_corpus.py --check --source wave1/corpus.jsonl
"$python_bin" -B audit.py "$archive"
"$python_bin" -B lookup_audit.py "$archive"
"$python_bin" -B figures.py
"$python_bin" -B lookup_figure.py
