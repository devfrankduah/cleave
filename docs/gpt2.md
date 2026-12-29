# GPT-2's tokens

cleave trains its own tokenizers, and those have their own ids. It can also use the
50,000 merges OpenAI published for GPT-2, and then it gives GPT-2's ids:

```bash
python -m cleave.gpt2 "Hello world, naïve café"
```

```
Hello| world|,| naïve| café
[15496, 995, 11, 41492, 40304]
```

The first run downloads the merges, 456 KB, to `gpt2-merges.bpe` in the current folder
and checks that they're the published ones. In Python:

```python
from cleave.gpt2 import GPT2Tokenizer, fetch_merges

tok = GPT2Tokenizer.load(fetch_merges())
ids = tok.encode("Hello world")
```

`<|endoftext|>` in a text becomes one id, 50256, which tells GPT-2 that a document ended.
Take it out of text you don't trust.

## What had to change

The merging is the code in `cleave/bpe.py`. Two other things decide the ids:

- **The first 256 ids.** They're single bytes in both, but GPT-2 numbers the printable ones
  first. `!` is 0 there and 33 in cleave.
- **The split before merging.** GPT-2 keeps letters, digits and everything else apart, so
  `2nd` is `2` and `nd`. It also splits off endings such as `'s`, but only in lower case:
  `IT'S` becomes `IT`, `'` and `S`. Its pattern asks for `\p{L}`, any letter in Unicode,
  which Python's `re` doesn't have. cleave reads the letters and numbers from Python's
  `unicodedata` and puts them in the pattern as ranges.

## How it was checked

`tests/gpt2_against_tiktoken.py` encodes the same text with cleave and with
[tiktoken](https://github.com/openai/tiktoken), OpenAI's own tokenizer, and compares every
id. This is `--large` on 2026-12-28, with tiktoken 0.14.0 and Python 3.13.18:

| Text | Tokens | Differences |
| ---- | -----: | ----------- |
| All 50,257 tokens, by the bytes they stand for | 50,257 | none |
| Every valid code point, in eight places | 43,687,508 | none |
| 200,000 random strings | 4,292,217 | 8 strings, explained below |
| This repository's files | 70,569 | none |
| The first 100 MB of the English Wikipedia, with its markup | 29,013,572 | none |
| 2,009 sentences in each of 204 languages ([FLORES-200](https://github.com/facebookresearch/flores)) | 47,811,369 | none |
| The source code of Python 3.13.9 | 37,268,802 | none |

CI runs the first four on every pull request, with Python 3.11, 3.14 and 3.15.

## Where the ids can differ

Unicode adds letters every year or so, and each program has the version it was built with.
Python 3.13 has Unicode 15.1 and tiktoken 0.14.0 has 16.0, so 4,382 characters are letters
or numbers to tiktoken and nothing in particular to Python. 3,995 of them are Egyptian
hieroglyphs.

It only matters when that changes where the text is cut. In all 8 strings above, one of
those characters comes right before `'s`. tiktoken sees a letter and then the ending `'s`.
Python sees two marks, the character and the apostrophe, and then an `s`.

Python 3.14 has the same version as tiktoken. There the two agree on every character, and
CI finds no difference in any of its texts, those 8 strings included. Python 3.15 has
Unicode 17.0 and knows letters that tiktoken doesn't.

The script finds these characters by itself. A text that differs passes only if the ids are
the same once they're taken out.
