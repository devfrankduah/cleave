# Byte-pair encoding

## What a tokenizer is for

A language model reads integers, not text. A tokenizer maps text to a list of
integers (token ids) and back. The two obvious choices both fail. One id per
character makes sequences long. One id per word needs a huge vocabulary and
still has nothing for a word it never saw.

Byte-pair encoding (BPE) sits in between. Common chunks of text get one id
each, and anything rare is spelled out from smaller pieces.

## Training: start from bytes, merge the most common pair

Cleave starts with 256 tokens, one for each possible byte value. Training
turns the corpus into bytes and repeats one step: find the pair of adjacent
tokens that occurs most often, give that pair a new id, and replace it
everywhere. Each step adds one token, and training stops when the vocabulary
reaches `vocab_size`.

Here are the first five merges cleave learns from
`"low lower lowest low lower lowest low"`:

| New id | Merge             | Result     |
| ------ | ----------------- | ---------- |
| 256    | `o` + `w`         | `ow`       |
| 257    | `l` + `ow`        | `low`      |
| 258    | space + `low`     | ` low`     |
| 259    | ` low` + `e`      | ` lowe`    |
| 260    | ` lowe` + `s`     | ` lowes`   |

Merges build on earlier merges, so a token can stand for a long run of bytes.
`analyze.explain_token` shows the tree of merges behind any id.

## Encoding: apply the merges in the order they were learned

To encode, cleave turns the text into bytes and keeps applying the
earliest-learned merge that still fits, until none does. With the tokenizer
above, `"slow"` becomes `s` + `low`, and `"blower"` becomes `b` + `low` + `e`
+ `r`. Neither word was in the corpus, and both still encode.

`"lowest"` with no leading space encodes as `low` + `e` + `s` + `t`, not with
the ` lowes` token. Training only ever saw `lowest` after a space, so the
space is part of that token, and ` low` and `low` are different tokens.

## Why bytes and not characters

Every string, in any language, is a sequence of UTF-8 bytes, and all 256 byte
values are tokens from the start. So there's no "unknown" token: text the
tokenizer has never seen falls back to single bytes. Decoding concatenates
each token's bytes and reads them back as UTF-8, so
`decode(encode(text)) == text` for any valid Unicode text.

That round-trip is cleave's main correctness property, and the tests check it
on the kinds of text that break tokenizers: emoji sequences, combining marks,
lookalike letters, invisible characters and mixed scripts. See
[invisible-characters.md](../invisible-characters.md) for what those look like
as tokens.

## Pre-tokenization

Before merging, a regex cuts the text into words, runs of punctuation and runs
of whitespace, with a leading space kept on the word after it. Merges never
cross those cuts, so a token never glues the end of one word to the start of
the next. The pieces always join back to the exact input, so the cut can't
lose anything.

GPT-2 uses a similar pattern, but it keeps digits apart from letters, so `2nd`
is two pieces there and one here. Its pattern is written for the third-party
`regex` module. [gpt2.py](../../cleave/gpt2.py) builds the same one for the
standard library's `re`, to give [GPT-2's own ids](../gpt2.md).

## Special tokens

Strings like `<|endoftext|>` can be reserved as special tokens. They get their
own ids, right after the 256 bytes. Encoding maps them straight to that id,
and training never merges them into anything else.

## The vocabulary-size trade-off

A larger `vocab_size` means more merges, so common text takes fewer tokens:
shorter sequences for the model, at the cost of a bigger embedding table. On
the demo corpus, the 512-token tokenizer averages 2.31 bytes per token.

## Tests that back this up

In `tests/test_cleave.py`:

- `test_roundtrip_is_lossless` and the five `test_roundtrip_*` tests for
  zero-width characters, lookalike letters, emoji, combining marks and mixed
  scripts: decode returns the exact input.
- `test_known_merge_happens`: the most frequent pair is merged first.
- `test_more_merges_means_fewer_tokens` and `test_bpe_actually_compresses`:
  more merges give fewer tokens.
- `test_pretokenizer_tiles_input`: the pre-tokenizer's pieces join back to
  the input.
- `test_special_tokens_not_split`: a special token is always one id.
- `test_training_is_deterministic`: the same corpus gives the same merges.
- `test_lone_surrogate_is_rejected`: a lone surrogate isn't valid Unicode text
  and raises `UnicodeEncodeError` rather than being guessed at.
