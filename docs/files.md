# What's in the repository

| File | What it does |
| ---- | ------------ |
| `cleave/bpe.py` | the tokenizer: training, `encode`, `decode`, special tokens, JSON save and load |
| `cleave/gpt2.py` | GPT-2's tokenizer: reads its published merges and gives its ids |
| `cleave/analyze.py` | token counts, compression ratio, per-token breakdown, cost estimates, and `explain_token`, which shows the merges behind an id |
| `cleave/export_html.py` | bundles a trained tokenizer into one HTML file that encodes in the browser |
| `cleave/corpus.py` | a small built-in training corpus with several scripts in it |
| `cleave/demo.py` | trains on that corpus and prints merges, a tokenized sample and a merge tree |
| `data/invisible-characters.json` | 433 characters that hide text or imitate letters, in five categories (zero-width, tags, bidi, variation selectors, lookalikes), as plain-ASCII JSON |
| `data/invisible-characters.schema.json` | its JSON Schema (draft 2020-12) |
| `data/checksums.py`, `data/SHA256SUMS` | the sha256 of both files, and a script that checks them |
| `docs/concepts/bpe.md` | how BPE training, encoding, pre-tokenization and special tokens work, with a worked example |
| `docs/gpt2.md` | how to get GPT-2's ids, how they were checked, and the characters where they can differ |
| `docs/invisible-characters.md` | how zero-width characters, lookalike letters and combining marks tokenize, with measured token counts |
| `tests/test_cleave.py` | the tests the claims table names; runs with or without pytest |
| `tests/gpt2_against_tiktoken.py` | compares the ids with OpenAI's own tokenizer |
| `CHANGELOG.md`, `CITATION.cff` | what changed and when, and how to cite cleave or the corpus |
| `Makefile` | `make demo`, `make html`, `make test` and `make clean` |
