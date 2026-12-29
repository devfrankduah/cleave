# Cleave

[![CI](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml/badge.svg)](https://github.com/devfrankduah/cleave/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

A language model reads numbers, and a tokenizer turns text into them. It cuts the text into
pieces, called tokens, and gives each piece a number. This is how cleave cuts up a sentence, with
the numbers below it:

```text
The| model| rea|ds| to|kens|,| not| t|ext|.
367, 390, 384, 302, 284, 345, 44, 380, 257, 321, 46
```

Cleave is written from scratch in Python with nothing but the standard library. It's for learning
how tokenizers work, and [glassbox](https://github.com/devfrankduah/glassbox), my small language
model in NumPy, can use it.

- It learns its pieces from a text you give it. It starts from single bytes and joins the pair
  that's most frequent, over and over, so ` the` ends up as one piece. That's called byte pair
  encoding (BPE), and [docs/concepts/bpe.md](docs/concepts/bpe.md) explains it with an example.
- The numbers turn back into the same text, byte for byte.
- It can use the pieces that OpenAI published for GPT-2 instead, and then it gives GPT-2's
  numbers. I compared 114 million of them with OpenAI's own tokenizer, and they were all the same.
  [docs/gpt2.md](docs/gpt2.md) says how, and where the two can differ.
- It can write a trained tokenizer to one HTML page. You type in it and see the pieces, with no
  server.
- It comes with a list of [433 characters](docs/invisible-characters.md) that people can't see or
  that imitate letters. They can hide text from a person and still cost tokens: with a zero-width
  space after every character, a sentence of 137 characters goes from 74 tokens to 545.

## Try it

You need Python 3.11 or newer (`python3 --version` shows yours) and nothing else.

```bash
git clone https://github.com/devfrankduah/cleave.git
cd cleave
python3 -m venv .venv
source .venv/bin/activate
python -m cleave.demo
```

The demo trains on a small built-in text and cuts up the sentence above, with an emoji and a few
other harder characters added. Three more commands:

| Command | What it does |
| ------- | ------------ |
| `python -m cleave.export_html` | trains on the built-in text and writes `cleave_tokenizer.html`, the page for a browser. For a tokenizer of your own, `build_html(tok)` in `cleave.export_html` returns the page |
| `python tests/test_cleave.py` | runs the tests. One needs `node` and one check needs `jsonschema`, and they're skipped without them |
| `python data/checksums.py` | checks that the list of 433 characters is the one that `data/SHA256SUMS` describes |

In your own code, from the cloned folder:

```python
from cleave import BPETokenizer
from cleave.corpus import SAMPLE_CORPUS

tok = BPETokenizer()
tok.train(SAMPLE_CORPUS, vocab_size=512)    # 256 single bytes and 256 joined pieces

ids = tok.encode("hello 🌍 café 日本")
assert tok.decode(ids) == "hello 🌍 café 日本"
```

On Windows, use Command Prompt, with `py` instead of `python3` and
`.venv\Scripts\activate` instead of the `source` line. (PowerShell blocks that script by
default.) The `python3` that comes with Apple's developer tools is 3.9: get a newer one from
[python.org](https://www.python.org/downloads/) or with `brew install python`, then open a new
terminal. On Debian and Ubuntu you also need the `python3-venv` package.

## What it can't do

- GPT-2's are the only published pieces it can load. Newer models have their own, so its counts
  aren't the ones an API would bill you for.
- Training is slow: learning 256 pieces from 103 KB of text takes 2.5 s on my laptop, and a text
  of several megabytes takes minutes.

[docs/limits.md](docs/limits.md) has the rest.

## More

- [Each claim and the test behind it](docs/tests.md)
- [What each file is for](docs/files.md)
- [How characters you can't see are tokenized](docs/invisible-characters.md)

Cleave is finished: I fix bugs and don't add features.

Related: [glassbox](https://github.com/devfrankduah/glassbox) has a copy of cleave and can train on
its tokens. [forge](https://github.com/devfrankduah/forge) fine-tunes a copy of glassbox's
transformer. [winnow](https://github.com/devfrankduah/winnow) shows when the tools an AI app
uses have changed, and its tests use a copy of the 433 characters.

## License

MIT. See [LICENSE](LICENSE).
