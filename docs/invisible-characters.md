# How invisible characters tokenize

Some text doesn't look like what it is. A zero-width space is invisible, a
Cyrillic `а` looks exactly like a Latin `a`, and `é` can be one code point or
two. A tokenizer sees the bytes, not the rendering, so these strings get
different tokens from the text they imitate. That's the right behavior for a
lossless tokenizer, and it's also why a prompt with hidden characters can act
differently from the prompt you see.

Every count below comes from the demo tokenizer: `BPETokenizer()` trained on
`SAMPLE_CORPUS` with `vocab_size=512`, the one `python -m cleave.demo` builds.

| Text (escaped)            | What it hides                 | Tokens | Pre-tokenizer pieces              |
| ------------------------- | ----------------------------- | ------ | --------------------------------- |
| `password`                | nothing                       | 7      | `password`                        |
| `pass\u200bword`          | zero-width space              | 10     | `pass`, `\u200b`, `word`          |
| `pass\u200dword`          | zero-width joiner             | 10     | `pass`, `\u200d`, `word`          |
| `pass\u00adword`          | soft hyphen                   | 9      | `pass`, `\u00ad`, `word`          |
| `hello`                   | nothing                       | 4      | `hello`                           |
| `\ufeffhello`             | byte-order mark               | 7      | `\ufeff`, `hello`                 |
| `invoice\u202egnp.exe`    | right-to-left override        | 14     | `invoice`, `\u202e`, `gnp`, `.`, `exe` |
| `admin`                   | nothing                       | 4      | `admin`                           |
| `\u0430dmin`              | Cyrillic `а` in place of `a`  | 5      | `\u0430dmin`                      |
| `caf\u00e9`               | nothing (NFC, one code point) | 1      | `café`                            |
| `cafe\u0301`              | NFD, `e` plus combining accent | 4     | `cafe`, `\u0301`                  |

Three things to take from it:

- **An invisible character cuts the word in two.** Zero-width characters
  aren't letters, digits or whitespace, so the pre-tokenizer treats them as
  punctuation and splits the word around them. `pass\u200bword` loses the
  merges that `password` had, and the zero-width space itself costs 3 raw
  byte tokens.
- **A lookalike never shares ids with the word it copies.** `\u0430dmin` is a
  different byte sequence from `admin`, so it gets different tokens. With the
  right-to-left override, `invoice\u202egnp.exe` renders as `invoiceexe.png`
  but tokenizes as what it is.
- **Nothing is normalized.** The one-code-point and two-code-point spellings
  of `café` encode differently, and each decodes back to its own spelling. If
  you want them treated alike, normalize (for example
  `unicodedata.normalize("NFC", text)`) before encoding. Cleave doesn't do it
  for you, because that would break the round-trip.

The tests that pin these down are `test_roundtrip_zero_width_characters`,
`test_roundtrip_lookalike_letters` and `test_roundtrip_combining_marks` in
`tests/test_cleave.py`. Exact token counts depend on the training corpus;
the splits and the differences don't.

To see a string's tokens yourself:

```python
from cleave import BPETokenizer, token_breakdown
from cleave.corpus import SAMPLE_CORPUS

tok = BPETokenizer().train(SAMPLE_CORPUS, vocab_size=512)
for t in token_breakdown(tok, "pass\u200bword"):
    print(t["id"], t["bytes"], repr(tok.token_bytes(t["id"])))
```
