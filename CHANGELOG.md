# Changelog

The package has one version, in `pyproject.toml`. The corpus in `data/` has its
own, in its `version` field, which goes up by one whenever a character or a field
changes. There are no tagged releases yet: 0.1.0 is what's on `main`.

## 0.1.0

2026-12-28

- `cleave/gpt2.py` reads GPT-2's published merges and gives GPT-2's token ids.
  `tests/gpt2_against_tiktoken.py` compares them with OpenAI's tokenizer.

2026-12-25

- Fixed: training a tokenizer a second time gave some tokens the same id, and text
  came back changed. Training starts over now.
- Fixed: a special token listed twice took the id of the first merge.
- Fixed: a special token with half of a surrogate pair in it was accepted, and `save`
  then failed after it had emptied the file. `BPETokenizer` now refuses the token, and
  `save` no longer empties the file for a tokenizer it can't write out as UTF-8.
- Fixed: the exported page stopped updating when the text was exactly the name of a
  built-in property, such as `constructor`.
- The corpus has a JSON Schema, and `data/checksums.py` checks both files against
  `data/SHA256SUMS`. The corpus itself hasn't changed since version 1.
- `CITATION.cff` and this file.

2026-12-22

- Version 1 of the corpus: 433 characters in five categories.

2026-12-21

- Fixed: the exported page gave other token ids than Python for text with
  U+FEFF, U+0085 or U+001C to U+001F in it, because JavaScript's `\s` isn't
  Python's.
- Measured how many tokens hidden characters add to a sentence.

2026-12-16

- Python 3.11 is the oldest supported version. It was 3.9.

2026-07-25

- First version: training, `encode`, `decode`, special tokens, saving and
  loading, the browser page and the analysis helpers.
- Fixed: `decode` raises a `ValueError` for an id the tokenizer never made.
