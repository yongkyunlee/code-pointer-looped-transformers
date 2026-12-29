# Highlighter scale

The passages and saved results of an earlier run that two experiments in this group read.

[corpus.jsonl](corpus.jsonl) holds 240 passages: prose, C code, arithmetic and key lookup, with 12 test and 3 calibration passages per category for each of seeds 101, 202, 303 and 404. [CORPUS.md](CORPUS.md) gives the sources. [highlighter-answers](../highlighter-answers/) and [loop-words](../loop-words/) reuse these passages. `highlighter-answers` also compares its answers with the first-token scores in the results archive.

## Files

- `build_corpus.py`, rebuilds `corpus.jsonl` from two checksum-verified public-domain archives
- `corpus.jsonl`, `CORPUS.md`, the frozen passages and their sources
- `highlighter-scale-results.zip`, the raw token rows, logs and the source that ran

## Run

```sh
python build_corpus.py gutenberg.zip sqlite-amalgamation-3460100.zip --out corpus.jsonl
```

`build_corpus.py` needs NLTK's `gutenberg.zip` and the SQLite 3.46.1 amalgamation ZIP linked in CORPUS.md.
