# Cleave

[![CI](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

A language model reads numbers, and a tokenizer turns text into them. Cleave is a
tokenizer written from scratch in Python, using only the standard library. I built it
for [glassbox](https://github.com/devfrankduah/glassbox), my small transformer in NumPy.

- It trains on any text and turns text into numbers (tokens) and back without losing a byte.
- It exports a trained tokenizer to one HTML file that works in a browser with no server.
- It comes with [433 characters](docs/invisible-characters.md) that hide text or imitate
  letters, and a measurement of how many tokens they add.

The method is byte pair encoding (BPE). It starts from single bytes and joins the pair that's
most frequent, over and over, so a common piece like ` the` ends up as one token.
[docs/concepts/bpe.md](docs/concepts/bpe.md) explains it with a worked example.

## Try it

You need Python 3.11 or newer (`python3 --version` shows yours) and nothing else.

```bash
git clone https://github.com/devfrankduah/cleave.git
cd cleave
python3 -m venv .venv
source .venv/bin/activate
python -m cleave.demo
```

The demo trains on a small built-in text and shows how a sentence is cut up. Three more commands:

| Command | What it does |
| ------- | ------------ |
| `python -m cleave.export_html` | trains on the built-in text and writes `cleave_tokenizer.html`, the page for a browser. For a tokenizer of your own, `build_html(tok)` in `cleave.export_html` returns the page |
| `python tests/test_cleave.py` | runs the tests. One needs `node` and one check needs `jsonschema`, and they're skipped without them |
| `python data/checksums.py` | checks the 433 characters against their published checksums |

In your own code, from the cloned folder:

```python
from cleave import BPETokenizer
from cleave.corpus import SAMPLE_CORPUS

tok = BPETokenizer()
tok.train(SAMPLE_CORPUS, vocab_size=512)

ids = tok.encode("hello 🌍 café 日本")
assert tok.decode(ids) == "hello 🌍 café 日本"
```

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that script by
default.) The `python3` that comes with Apple's developer tools is 3.9: get a newer one from
[python.org](https://www.python.org/downloads/) or with `brew install python`, then open a new
terminal. On Debian and Ubuntu you also need the `python3-venv` package.

## What it can't do

- It can't load the vocabulary of GPT-2, tiktoken or Hugging Face, so its counts aren't the
  ones an API would bill you for.
- Training is slow: 256 merges on 103 KB of text take 2.5 s on my laptop, and a text of several
  megabytes takes minutes.

[docs/limits.md](docs/limits.md) has the rest.

## More

- [Each claim and the test behind it](docs/tests.md)
- [What each file is for](docs/files.md)
- [How characters you can't see are tokenized](docs/invisible-characters.md)

Cleave is finished: I fix bugs and don't add features.

Related: [glassbox](https://github.com/devfrankduah/glassbox) can read cleave's tokens, from a
copy of it. [forge](https://github.com/devfrankduah/forge) fine-tunes a copy of glassbox's
transformer. [winnow](https://github.com/devfrankduah/winnow) shows when the tools an AI app
uses have changed, and its tests use a copy of the 433 characters.

## License

MIT. See [LICENSE](LICENSE).
