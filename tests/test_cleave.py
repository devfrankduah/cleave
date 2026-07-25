"""
Tests for Cleave's byte-level BPE. Pure stdlib, no test framework needed:

    python tests/test_cleave.py

The headline test is round-trip losslessness on adversarial Unicode -- that's the
property that makes byte-level BPE trustworthy, and the analogue of the gradient
checks in the sibling projects.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cleave.bpe import BPETokenizer, _PAT, _merge

_PASS = 0
_FAIL = 0


def check(name, cond):
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"PASS  {name}")
    else:
        _FAIL += 1
        print(f"FAIL  {name}")


CORPUS = (
    "the cat sat on the mat. the dog sat on the log. "
    "she sells sea shells by the sea shore. "
    "to be or not to be, that is the question. "
) * 20


# --------------------------------------------------------------------------
# The centerpiece: lossless round-trip on hard inputs
# --------------------------------------------------------------------------

def test_roundtrip_is_lossless():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=400)
    cases = [
        "",                                   # empty
        "hello world",                        # plain ascii
        "the cat sat on the mat",             # in-domain
        "     ",                              # whitespace only
        "\n\t mixed\twhitespace\n",           # tabs / newlines
        "café naïve résumé Zürich",           # latin accents
        "日本語のテキストです",                  # japanese
        "Здравствуй, мир",                    # cyrillic
        "emoji: 🙂🚀🇬🇭 and ✨",              # multi-byte emoji incl. flag
        "math ∑∫≠∞ and 数学",                 # symbols + cjk
        "mixed café 日本 🚀 test 123!?",       # everything at once
        "\x00\x01\x02 control bytes",         # low control chars
    ]
    all_ok = True
    for s in cases:
        back = tok.decode(tok.encode(s))
        if back != s:
            all_ok = False
            print(f"    round-trip FAILED on {s!r} -> {back!r}")
    check("round-trip is lossless on adversarial unicode", all_ok)


def test_roundtrip_on_random_bytes_as_text():
    # any valid string, however weird, must survive
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    s = "".join(chr(c) for c in range(0x80)) + "🌍" * 5 + "π≈3.14159"
    check("round-trip survives full ascii range + emoji", tok.decode(tok.encode(s)) == s)


# --------------------------------------------------------------------------
# Pre-tokenization tiles the string (no gaps, no overlaps)
# --------------------------------------------------------------------------

def test_pretokenizer_tiles_input():
    samples = ["hello world!", "café 日本 🚀", "  spaced   out  ", "a,b;c.d!e?"]
    ok = all("".join(_PAT.findall(s)) == s for s in samples)
    check("pre-tokenizer pieces concatenate back to the input", ok)


# --------------------------------------------------------------------------
# Training behavior
# --------------------------------------------------------------------------

def test_vocab_size_is_honored():
    # A high-diversity corpus (many distinct byte pairs) can reach the target
    # exactly. We build one from varied words so merges don't run out early.
    import random
    rng = random.Random(0)
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
             "hotel", "india", "juliet", "kilo", "lima", "mike", "november",
             "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform"]
    big_corpus = " ".join(rng.choice(words) for _ in range(3000))
    tok = BPETokenizer()
    tok.train(big_corpus, vocab_size=350)
    check(f"vocab size reached exactly on a diverse corpus (got {tok.vocab_size})",
          tok.vocab_size == 350)

    # A tiny corpus stops early rather than inventing empty merges: the result
    # never EXCEEDS the request (honest cap, no padding).
    small = BPETokenizer()
    small.train("ab ab ab ", vocab_size=350)
    check("vocab size never exceeds the request (stops when corpus collapses)",
          small.vocab_size <= 350)


def test_training_is_deterministic():
    a = BPETokenizer(); a.train(CORPUS, vocab_size=320)
    b = BPETokenizer(); b.train(CORPUS, vocab_size=320)
    check("training is deterministic (same merges both runs)", a.merges == b.merges)


def test_bpe_actually_compresses():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=500)
    # on in-domain text, tokens should be well under raw byte count
    ratio = tok.compression_ratio("the cat sat on the mat and the dog sat")
    check(f"BPE compresses in-domain text (>1.5 bytes/token, got {ratio:.2f})",
          ratio > 1.5)


def test_known_merge_happens():
    # a corpus where "ab" is overwhelmingly the most common pair
    tok = BPETokenizer()
    tok.train("ab " * 200, vocab_size=257)   # exactly one merge allowed
    merged = list(tok.merges.values())
    # that one merge must fuse ord('a'),ord('b')
    check("most-frequent pair is merged first", (ord("a"), ord("b")) in tok.merges)


def test_more_merges_means_fewer_tokens():
    small = BPETokenizer(); small.train(CORPUS, vocab_size=300)
    big = BPETokenizer(); big.train(CORPUS, vocab_size=600)
    probe = "she sells sea shells by the sea shore"
    check("a larger vocab yields fewer or equal tokens",
          len(big.encode(probe)) <= len(small.encode(probe)))


# --------------------------------------------------------------------------
# Special tokens
# --------------------------------------------------------------------------

def test_special_tokens_roundtrip():
    tok = BPETokenizer(special_tokens=["<|endoftext|>", "<|user|>"])
    tok.train(CORPUS, vocab_size=400)
    s = "<|user|> hello there <|endoftext|>"
    ids = tok.encode(s)
    check("special token maps to its reserved id",
          tok.specials["<|endoftext|>"] in ids and tok.specials["<|user|>"] in ids)
    check("text with special tokens round-trips", tok.decode(ids) == s)


def test_special_tokens_not_split():
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train(CORPUS, vocab_size=400)
    # the whole marker is exactly one token
    ids = tok.encode("hi<|endoftext|>")
    check("special token is a single token, not split",
          ids.count(tok.specials["<|endoftext|>"]) == 1)


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------

def test_save_load_roundtrip():
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train(CORPUS, vocab_size=420)
    probe = "the cat sat 🚀 café <|endoftext|>"
    ids_before = tok.encode(probe)
    p = os.path.join(tempfile.mkdtemp(), "tok.json")
    tok.save(p)
    reloaded = BPETokenizer.load(p)
    check("reloaded tokenizer produces identical ids", reloaded.encode(probe) == ids_before)
    check("reloaded tokenizer decodes identically", reloaded.decode(ids_before) == probe)


def test_encode_decode_identity_stress():
    # train once, verify identity across many slices of the corpus
    tok = BPETokenizer(); tok.train(CORPUS, vocab_size=450)
    ok = True
    for i in range(0, len(CORPUS) - 40, 37):
        s = CORPUS[i:i + 40]
        if tok.decode(tok.encode(s)) != s:
            ok = False; break
    check("encode->decode is identity across many corpus slices", ok)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
    print(f"\n{_PASS}/{_PASS + _FAIL} tests passed.")
    sys.exit(1 if _FAIL else 0)
