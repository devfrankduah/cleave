# Cleave

[![CI](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

A byte-level BPE (byte pair encoding) tokenizer written from scratch in Python,
using only the standard library. A language model reads numbers, and a tokenizer
turns text into them. This one trains on any text, turns text into token ids and
back without losing a byte, and exports to a single HTML file that tokenizes in
the browser with no server.

It comes with a [set of 433 characters](docs/invisible-characters.md) that hide
text or imitate letters, and a measurement of how many tokens such characters add.

**Status: complete.** It does what I built it to do. I'll fix bugs, but I'm not
adding features.

I built it as the tokenizer layer for
[glassbox](https://github.com/devfrankduah/glassbox), my NumPy transformer,
which tokenizes with a vendored copy of it through `BPEDataset` (characters
are still its default).

## Quick start

Cleave needs Python 3.11 or newer and nothing else. Check with
`python3 --version`. The `python3` that comes with Apple's developer tools is
3.9; get a newer one from [python.org](https://www.python.org/downloads/) or
with `brew install python`, then open a new terminal. On Debian and Ubuntu you
also need the `python3-venv` package.

```bash
git clone https://github.com/devfrankduah/cleave.git
cd cleave
python3 -m venv .venv
source .venv/bin/activate
python -m cleave.demo
```

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that
script by default.) Once the virtual environment is active, `python` means the
Python you created it with.

The demo trains on the built-in corpus and tokenizes a sample. Three more
commands:

| Command | What it does |
| ------- | ------------ |
| `python -m cleave.export_html` | trains on the built-in corpus and writes `cleave_tokenizer.html`, a static browser tokenizer. For your own, `build_html(tok)` in `cleave.export_html` returns the page |
| `python tests/test_cleave.py` | runs the tests (they run under pytest too, if you have it). One test needs `node` and one check needs `jsonschema`. Without them, each is skipped |
| `python data/checksums.py` | checks the character corpus against its published checksums |

As a library, from the cloned folder:

```python
from cleave import BPETokenizer
from cleave.corpus import SAMPLE_CORPUS

tok = BPETokenizer()
tok.train(SAMPLE_CORPUS, vocab_size=512)

ids = tok.encode("hello 🌍 café 日本")
assert tok.decode(ids) == "hello 🌍 café 日本"
```

## What it guarantees, and the test behind each claim

The tests are in `tests/test_cleave.py`, apart from the comparison with tiktoken.

| Claim | Test |
| ----- | ---- |
| `decode(encode(text)) == text` for any valid Unicode text, including 500 seeded strings of random code points, half of them drawn from all 17 planes | `test_roundtrip_is_lossless`, `test_roundtrip_on_random_bytes_as_text`, `test_roundtrip_on_random_code_points`, `test_encode_decode_identity_stress` |
| That includes zero-width characters, lookalike letters, emoji sequences, combining marks and mixed scripts | `test_roundtrip_zero_width_characters`, `test_roundtrip_lookalike_letters`, `test_roundtrip_emoji`, `test_roundtrip_combining_marks`, `test_roundtrip_mixed_scripts` |
| A lone surrogate, which isn't valid Unicode, raises `UnicodeEncodeError` instead of being guessed at, in text and in a special token | `test_lone_surrogate_is_rejected` |
| The exported page's JavaScript encoder gives the same ids as the Python one on the tested texts. With the letters under [Limitations](#limitations) it can differ | `test_exported_js_encoder_matches_python` (runs the page's code under node) |
| The most frequent pair is merged first, and training is deterministic | `test_known_merge_happens`, `test_training_is_deterministic` |
| More merges never give more tokens (the smaller vocab's merges are a prefix of the larger one's, checked along with 300 seeded probes), and a sentence like the training text comes to over 1.5 bytes per token with a 500-token vocabulary | `test_more_merges_means_fewer_tokens`, `test_bpe_actually_compresses` |
| A special token is always one id, and text containing special tokens round-trips | `test_special_tokens_not_split`, `test_special_tokens_roundtrip`, `test_overlapping_specials_prefer_longest`, `test_special_token_listed_twice_has_one_id` |
| Training learns nothing from the text of a special token | `test_training_leaves_special_tokens_out` |
| Training a tokenizer again starts over, and it still round-trips | `test_training_again_starts_over` |
| A saved and reloaded tokenizer gives identical ids, whatever its special tokens are | `test_save_load_roundtrip`, `test_save_load_no_merges_restores_state`, `test_save_load_random_tokenizers` |
| Decoding an id the tokenizer never made raises a `ValueError` that names it | `test_decode_out_of_range_id_raises_valueerror` |
| The invisible-character corpus has the right names, covers its full ranges, and every character in it round-trips | `test_invisible_corpus_is_well_formed` |
| The corpus matches its JSON Schema, and the schema refuses broken entries | `test_invisible_corpus_matches_its_schema` (needs `jsonschema`) |
| A changed, missing or added JSON file in `data/` no longer matches `data/SHA256SUMS` | `test_checksums_catch_any_change_to_the_data` |
| With GPT-2's published merges, `GPT2Tokenizer` gives the ids OpenAI's tiktoken gives, on every valid code point, 200,000 random strings and this repository's files, except next to letters newer than Python's copy of Unicode ([docs/gpt2.md](docs/gpt2.md)) | `tests/gpt2_against_tiktoken.py`, which CI runs, and four tests that need no download, such as `test_gpt2_ids_are_the_published_ones` |
| The token counts in the inflation table in docs/invisible-characters.md are what the tokenizer gives, and every variant in it round-trips | `test_invisible_character_inflation_table` |

There are no runtime dependencies: `dependencies = []` in `pyproject.toml`. The
test job installs only pytest, coverage and jsonschema, and the comparison with
GPT-2 installs tiktoken.

## How it works

BPE starts from the 256 possible byte values and repeatedly merges the most
frequent adjacent pair into a new token. Common chunks like ` the` and `ing`
end up as one token each, and anything rare falls back to smaller pieces,
down to single bytes. Because every string is UTF-8 bytes and every byte is
already a token, there's no "unknown" token and decoding is exact.

[docs/concepts/bpe.md](docs/concepts/bpe.md) walks through training,
encoding, pre-tokenization and special tokens with a worked example.
[docs/invisible-characters.md](docs/invisible-characters.md) shows how
zero-width characters, lookalike letters and combining marks tokenize, with
measured token counts, and describes the character corpus in
[data/invisible-characters.json](data/invisible-characters.json).

## Files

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

## Limitations

- **Simplified pre-tokenization.** A tokenizer you train here splits text with
  a simpler pattern than GPT-2's, which keeps letters and digits together. It
  never affects the round-trip, since the pieces always join back to the
  input. Only `GPT2Tokenizer` splits the way GPT-2 does.
- **Slow training.** Each merge recounts every pair in the corpus. On my
  laptop, 256 merges take 0.5 s on 21 KB and 2.5 s on 103 KB, and the time
  grows with corpus size times the number of merges. A multi-megabyte corpus
  takes minutes. Production tokenizers update the counts incrementally.
- **Its own vocabularies, and GPT-2's.** It can't load tiktoken's newer ones or
  Hugging Face's, so its token counts aren't the ones an API would bill you for.
- **No normalization.** The one-code-point and two-code-point spellings of
  `é` encode differently. That's what keeps the round-trip exact; normalize
  before encoding if you want them treated alike.
- **The browser page uses the browser's Unicode tables.** Its encoder matches
  Python's on the tested inputs, but a browser with a newer Unicode version
  knows letters Python doesn't. Node 24 (Unicode 17.0) treats 9,039 code
  points as letters or numbers that Python 3.13 (Unicode 15.1) doesn't, and
  text that uses them can split differently.
- **Cost figures are illustrative.** `cost_estimate` multiplies the token
  count by reference rates to show scale. They aren't live prices.

## Related repos

- [glassbox](https://github.com/devfrankduah/glassbox): a small transformer in
  NumPy with every backward pass written by hand. `BPEDataset` there feeds it
  cleave's tokens.
- [forge](https://github.com/devfrankduah/forge): LoRA and DoRA fine-tuning in
  NumPy, on a copy of glassbox's transformer, and one LoRA layer with an int8
  base. It works on characters, so it doesn't use cleave.
- [winnow](https://github.com/devfrankduah/winnow): an MCP server that turns
  documents into compact Markdown and scans them for prompt injection. It also
  keeps the MCP tool definitions you approve and shows what changed in them. Its
  tests use a copy of `data/invisible-characters.json`.

## License

MIT. See [LICENSE](LICENSE).
