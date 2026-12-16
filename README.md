# Cleave

[![CI](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml)

**A byte-level BPE tokenizer, built from scratch in pure Python — the layer that
turns text into the integers a language model actually reads, and back again
without losing a single byte.**

No dependencies. Not NumPy, not `tokenizers`, not `tiktoken` — just the standard
library. It trains on any text, encodes and decodes with a **provably lossless
round-trip** on arbitrary Unicode, and exports to a single self-contained HTML
file that tokenizes live in the browser with no server.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none%20(stdlib)-brightgreen)
![Tests](https://img.shields.io/badge/tests-25%20passing-brightgreen)
![Round-trip](https://img.shields.io/badge/round--trip-lossless-brightgreen)

---

## Why this exists

Glassbox, Forge, and Crucible all run on toy character-level input. Real models
don't: they run on tokens. Cleave is the missing layer, so the set now covers the
whole lifecycle of working with a language model, every piece built by hand with
no frameworks:

- **Cleave** — turn text into tokens (this project).
- **Glassbox** — the transformer that consumes them, from scratch.
- **Forge** — adapt that model efficiently (LoRA / DoRA).
- **Crucible** — test what you build (honest eval + red-teaming).

Each stands alone — no shared imports — so any one can be demoed on its own.

## What it does

```bash
python -m cleave.demo          # train on the built-in corpus, see it tokenize
python -m cleave.export_html   # write a self-contained browser tokenizer (static)
python tests/test_cleave.py    # the test suite
```

```python
from cleave import BPETokenizer
tok = BPETokenizer()
tok.train(open("corpus.txt").read(), vocab_size=1024)

ids = tok.encode("hello 🌍 café 日本")
text = tok.decode(ids)
assert text == "hello 🌍 café 日本"      # always holds, by construction
```

## The idea, briefly

Byte-Pair Encoding starts from the 256 raw byte values and repeatedly fuses the
most frequent adjacent pair into a new token. Frequent chunks (`the`, ` and`,
`ing`) collapse to single tokens; anything rare or unseen still decomposes into
smaller known pieces, down to individual bytes if needed. That's how modern LLMs
tokenize.

**The byte-level part is the point.** Cleave does BPE over UTF-8 *bytes*, not
characters. Every possible input — any language, emoji, even a corrupt file — is
just bytes in 0..255, and all 256 are base tokens. So there is no "unknown
character," and decoding is exact:

```
decode(encode(text)) == text        # for ANY string, always
```

That lossless round-trip is Cleave's core correctness property — the analogue of
the gradient checks in the sibling projects — and the tests hammer it with emoji,
CJK, Cyrillic, accents, control bytes, and mixtures of all of them.

## What's in it

- `bpe.py` — the tokenizer: training (the merge loop), `encode`, `decode`,
  special tokens, JSON save/load. Fully commented.
- `analyze.py` — the practical layer: token counts, compression ratio,
  illustrative cost estimation, per-token breakdown, and a merge-tree explainer
  (“why is this one token”).
- `export_html.py` — bundles a trained tokenizer into one HTML file that runs the
  same encoder client-side. The exported JavaScript is verified to produce
  byte-identical token ids to the Python encoder.
- `demo.py`, `corpus.py`, `tests/`.

## Honest limitations

- **Simplified pre-tokenization.** The real GPT-2 split pattern needs the
  third-party `regex` module (for `\p{L}`); Cleave uses a faithful stdlib-only
  approximation. It tiles the input exactly, so it never affects losslessness,
  but the exact word/space boundaries can differ from GPT-2's.
- **Training is the simple O(N·V) algorithm** — recount pairs each merge. Great
  for learning and for corpora up to a few MB; a production tokenizer uses
  incremental counts and is far faster. The mechanism is identical; only the
  bookkeeping is naive.
- **Small vocabularies / corpora** here are for demonstration. Point it at a
  large corpus with a bigger `vocab_size` for a more useful tokenizer.
- **Cost figures are illustrative**, not live prices — they exist to show scale
  (cost = tokens × rate), not to quote any provider.
