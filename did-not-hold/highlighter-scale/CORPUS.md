# Passage sources and sampling

The frozen JSONL contains 240 distinct passages. Seeds 101, 202, 303 and 404 each contribute 12 test passages and three calibration passages per category. The same passage and seed go to every checkpoint. The test set contains 48 passages per category. Calibration uses different passages from the same sources and prompt families.

## Source material

**Prose.** The literary texts of Lewis Carroll's *Alice's Adventures in Wonderland*, Jane Austen's *Emma* and Herman Melville's *Moby-Dick* are in the US public domain. We took the text from NLTK's Gutenberg collection, using the three files named in the builder. The corpus contains short, complete paragraphs, one paragraph per example. We normalized whitespace and took ASCII paragraphs of 60–160 characters and 10–32 whitespace-separated words ending in sentence punctuation. The source field identifies the book and paragraph. Each seed contributes four test paragraphs and one calibration paragraph from each book. [NLTK source archive](https://raw.githubusercontent.com/nltk/nltk_data/5f09e470fe339e1a119dd174ca284129a3c7a5bb/packages/corpora/gutenberg.zip) · [Alice](https://www.gutenberg.org/ebooks/11) · [Emma](https://www.gutenberg.org/ebooks/158) · [Moby-Dick](https://www.gutenberg.org/ebooks/2701)

**Code.** The C passages are complete functions from SQLite 3.46.1, released August 13, 2024. The SQLite authors dedicated this code to the public domain. The builder selects ASCII functions of 65–160 characters with a single-line signature, one to nine indented body lines and an unindented closing brace. It excludes slash characters and duplicate names. These filters favor small functions. The source field identifies the function. [SQLite 3.46.1 amalgamation](https://www.sqlite.org/2024/sqlite-amalgamation-3460100.zip) · [SQLite public-domain dedication](https://www.sqlite.org/copyright.html)

**Arithmetic and lookup.** The generated text in these two categories is original to this experiment. To the extent copyright applies, the arithmetic and lookup text is dedicated to the public domain under CC0 1.0. The arithmetic prompt contains a worked example and asks for the last digit of a sum, a product or a product plus an addend, cycling through these operations in every stratum. Lookup passages assign four distinct digits to named keys in shuffled order. Alternating passages query an alias for one of the keys. Each passage ends in an equals sign immediately followed by the one-digit gold answer. The next-token prediction to score comes from the position immediately before that digit. [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

## Rebuilding

Download the two source archives linked above. Run the following from this directory with Python 3. The builder checks the SHA-256 of each archive and writes one JSON object per line in a fixed order. It uses separate deterministic random streams for each seed, split and category. Full passages are sampled without replacement. All inputs are ASCII. The SHA-256 of the distributed JSONL is `3141743c62180152b9604c5691732a6496abed57ff8df766b5e964e7b7e1ce98`.

```sh
python3 build_corpus.py gutenberg.zip sqlite-amalgamation-3460100.zip
```

The categories confound content with source, format and tokenization. Arithmetic and lookup share prompt templates between splits. A result on this corpus describes those passages and prompt families. Many of the source texts may have appeared in pretraining.
