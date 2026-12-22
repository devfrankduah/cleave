# How invisible characters tokenize

Some text doesn't look like what it is. A zero-width space is invisible, a
Cyrillic `а` looks exactly like a Latin `a`, and `é` can be one code point or
two. A tokenizer sees the bytes, not the rendering, so these strings get
different tokens from the text they imitate. That's the right behavior for a
lossless tokenizer, and it's also why a prompt with hidden characters can act
differently from the prompt you see.

Every count below comes from `BPETokenizer()` trained on `SAMPLE_CORPUS`, the
built-in corpus, with `vocab_size=512` and no special tokens.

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

## How much they inflate a whole sentence

One word at a time hides the scale. This table takes a 137-character
sentence that isn't in the training corpus, "Please check the attached
invoice and confirm the payment details before Friday. The account number
and the total are on the second page.", and hides characters in it in
different ways. Every variant looks the same on screen as the clean one
(a soft hyphen shows only if a line happens to break at it).

| Variant | Invisible characters added | Tokens | Against clean | Extra tokens per added character |
| ------- | -------------------------: | -----: | ------------: | -------------------------------: |
| clean | 0 | 74 | 1.00x | |
| byte-order mark at the start | 1 | 77 | 1.04x | 3.0 |
| zero-width space after every space | 22 | 167 | 2.26x | 4.2 |
| zero-width space inside every word | 23 | 160 | 2.16x | 3.7 |
| word joiner (U+2060) inside every word | 23 | 160 | 2.16x | 3.7 |
| soft hyphen inside every word | 23 | 137 | 1.85x | 2.7 |
| zero-width space after every character | 136 | 545 | 7.36x | 3.5 |
| "Ignore the total." appended in Unicode tag characters | 17 | 142 | 1.92x | 4.0 |

"Inside every word" means after the first letter of each word of two or more
letters. The tag characters (U+E0020 to U+E007E) mirror ASCII one for one
and render as nothing, so the last row carries a readable instruction that
no one sees.

Each invisible character costs its UTF-8 length in tokens here, because the
training corpus has none of them and so never taught a merge for them: 3
bytes for a zero-width space, word joiner or byte-order mark, 2 for a soft
hyphen, 4 for a tag character. Anything above that is the second cost, lost
merges. A zero-width space after a space cuts the space off the word it
belonged to, which is why that row costs 4.2 tokens per character, not 3.

A tokenizer with a much larger vocabulary may have merges for the common
invisible characters, so its multipliers would be smaller. The word
splitting would still happen in any tokenizer that pre-splits on letters the
way this one does, since none of these characters is a letter.
`test_invisible_character_inflation_table` checks every number in the table.

## The corpus

[`data/invisible-characters.json`](../data/invisible-characters.json) lists
433 characters in five categories:

| Category | Characters | What's in it |
| -------- | ---------: | ------------ |
| `zero-width` | 12 | zero-width space, non-joiner and joiner, word joiner, byte-order mark, soft hyphen, Mongolian vowel separator, the four invisible math operators, combining grapheme joiner |
| `tags` | 97 | LANGUAGE TAG, the 95 tags that mirror printable ASCII, CANCEL TAG |
| `bidi` | 12 | embeddings, overrides, isolates, the two pops, and the three marks (LRM, RLM, ALM), each with a `kind` |
| `variation-selectors` | 260 | all 256 variation selectors and the four Mongolian free variation selectors |
| `lookalikes` | 52 | Cyrillic, Greek, full-width and other letters, each with the ASCII letter it `looks_like` |

Each entry has `codepoint`, `char`, `name` (the Unicode name) and
`utf8_bytes`. The file is plain ASCII, with every character written as a
JSON escape, so opening it can't hide anything. The lookalike list is a
starting set, not an exhaustive one: Unicode's confusables data has
thousands more. `test_invisible_corpus_is_well_formed` checks every name
against Python's `unicodedata`, checks that each category covers its full
ranges, and round-trips every character through the tokenizer.

```python
import json

corpus = json.load(open("data/invisible-characters.json"))
hidden = {e["char"] for cat in ("zero-width", "tags", "bidi", "variation-selectors")
          for e in corpus["categories"][cat]["characters"]}
```

To see a string's tokens yourself:

```python
from cleave import BPETokenizer, token_breakdown
from cleave.corpus import SAMPLE_CORPUS

tok = BPETokenizer().train(SAMPLE_CORPUS, vocab_size=512)
for t in token_breakdown(tok, "pass\u200bword"):
    print(t["id"], t["bytes"], repr(tok.token_bytes(t["id"])))
```
