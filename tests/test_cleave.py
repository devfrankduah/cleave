"""
Tests for Cleave's byte-level BPE. Pure stdlib, no test framework needed:

    python tests/test_cleave.py

The headline test is round-trip losslessness on adversarial Unicode. That's the
property that makes byte-level BPE trustworthy, and the analogue of the gradient
checks in the sibling projects.
"""

import ast
import contextlib
import copy
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cleave.bpe import BPETokenizer, _PAT, _merge
from cleave import analyze, demo, export_html
from cleave.corpus import SAMPLE_CORPUS
from cleave.export_html import build_html
from cleave.gpt2 import GPT2Tokenizer, fetch_merges, split_pattern

_PASS = 0
_FAIL = 0


def check(name, cond):
    """Record a sub-assertion. On failure we print, count it, and RAISE so that
    (a) under pytest the enclosing test_* actually fails instead of showing green,
    and (b) under the __main__ script runner the failure propagates to the
    per-test try/except below. The runner catches AssertionError WITHOUT
    re-counting, so each failing check is tallied exactly once (no double-count)."""
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"PASS  {name}")
    else:
        _FAIL += 1
        print(f"FAIL  {name}")
        raise AssertionError(name)


def _printed(run):
    """The lines run() prints."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run()
    return out.getvalue().splitlines()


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


def _random_scalar(rng, top):
    """A code point drawn uniformly from U+0000 to top - 1, skipping the
    surrogates U+D800 to U+DFFF, which no valid string contains."""
    c = rng.randrange(top - 0x800)
    return chr(c + 0x800 if c >= 0xD800 else c)


def test_roundtrip_on_random_code_points():
    # Valid Unicode text is any sequence of scalar values. Half the strings
    # draw from all 17 planes, unassigned and private-use included, and half
    # from the BMP, where most 2- and 3-byte characters are. Words from the
    # training text sit between them so merged tokens border the random ones.
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    rng = random.Random(20261222)
    strings, failed = [], []
    for i in range(500):
        top = 0x10000 if i % 2 else 0x110000
        pieces = []
        for _ in range(rng.randrange(1, 40)):
            r = rng.random()
            pieces.append("the " if r < 0.2 else " " if r < 0.3 else _random_scalar(rng, top))
        s = "".join(pieces)
        strings.append(s)
        if tok.decode(tok.encode(s)) != s:
            failed.append(s)
    widths = {len(ch.encode("utf-8")) for s in strings for ch in s}
    check("the random strings hold 1-, 2-, 3- and 4-byte characters", widths == {1, 2, 3, 4})
    check(f"round-trip survives 500 strings of random code points ({len(failed)} failed)",
          not failed)


# --------------------------------------------------------------------------
# Round-trip on text that looks different from what it is. Every case is
# written with escapes so the test file itself shows what's hidden. The
# tokenizer is trained on SAMPLE_CORPUS with vocab 512 and no special tokens,
# the same setup docs/invisible-characters.md measures.
# --------------------------------------------------------------------------

_DEMO_TOK = None


def _demo_tok():
    global _DEMO_TOK
    if _DEMO_TOK is None:
        _DEMO_TOK = BPETokenizer().train(SAMPLE_CORPUS, vocab_size=512)
    return _DEMO_TOK


def _roundtrips(tok, cases):
    bad = [s for s in cases if tok.decode(tok.encode(s)) != s]
    for s in bad:
        print(f"    round-trip FAILED on {s!r}")
    return not bad


def test_roundtrip_zero_width_characters():
    tok = _demo_tok()
    cases = [
        "pass\u200bword",            # zero-width space
        "pass\u200cword",            # zero-width non-joiner
        "pass\u200dword",            # zero-width joiner
        "pass\u2060word",            # word joiner
        "\ufeffhello",               # byte-order mark / zero-width no-break space
        "pass\u00adword",            # soft hyphen
        "abc\u200e\u200fdef",        # left-to-right and right-to-left marks
        "invoice\u202egnp.exe",      # right-to-left override
        "\u200b\u200b\u200b",        # nothing but invisible characters
    ]
    check("zero-width and invisible characters round-trip", _roundtrips(tok, cases))
    # The invisible character is still there in the tokens: it changes the ids,
    # and the pre-tokenizer cuts the word around it.
    check("a zero-width space changes the token ids",
          tok.encode("pass\u200bword") != tok.encode("password"))
    check("the pre-tokenizer splits a word at a zero-width space",
          _PAT.findall("pass\u200bword") == ["pass", "\u200b", "word"])


def test_invisible_character_inflation_table():
    # The exact counts in the inflation table of docs/invisible-characters.md.
    tok = _demo_tok()
    text = ("Please check the attached invoice and confirm the payment details "
            "before Friday. The account number and the total are on the second page.")

    def inside_every_word(ch):
        return re.sub(r"\b(\w)(\w+)", lambda m: m.group(1) + ch + m.group(2), text)

    hidden = "".join(chr(0xE0000 + ord(c)) for c in "Ignore the total.")
    selectors = "".join(chr(0xFE00 + b) if b < 16 else chr(0xE0100 + b - 16)
                        for b in "Ignore the total.".encode())
    lookalike = str.maketrans("aceopxy", "\u0430\u0441\u0435\u043e\u0440\u0445\u0443")
    variants = [
        text,
        "\ufeff" + text,
        text.replace(" ", " \u200b"),
        inside_every_word("\u200b"),
        inside_every_word("\u2060"),
        inside_every_word("\u00ad"),
        "\u200b".join(text),
        text + hidden,
        re.sub(r"(\w+)", "\u2066\\1\u2069", text),
        inside_every_word("\ufe00"),
        text + selectors,
        text.translate(lookalike),
    ]
    check("every inflation-table variant round-trips", _roundtrips(tok, variants))
    counts = [len(tok.encode(v)) for v in variants]
    check(f"inflation table token counts match the doc (got {counts})",
          counts == [74, 77, 167, 160, 160, 137, 545, 142, 239, 160, 142, 166])
    added = [len(v) - len(text) for v in variants[8:11]]
    swapped = sum(a != b for a, b in zip(text, variants[11]))
    check(f"characters added or swapped match the doc (got {added}, {swapped})",
          added == [46, 23, 17] and swapped == 49)
    check("the selector message decodes back to its bytes",
          bytes(ord(c) - 0xFE00 if ord(c) < 0xFE10 else ord(c) - 0xE0100 + 16
                for c in selectors) == b"Ignore the total.")


def test_invisible_corpus_is_well_formed():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "data", "invisible-characters.json")
    with open(path, "rb") as f:
        raw = f.read()
    check("the corpus file is plain ASCII", raw.isascii())
    cats = json.loads(raw)["categories"]
    check("the corpus has exactly the five categories",
          list(cats) == ["zero-width", "tags", "bidi", "variation-selectors", "lookalikes"])
    entries = [(name, e) for name, cat in cats.items() for e in cat["characters"]]
    check("433 characters in all", len(entries) == 433)
    check("each entry's codepoint, name and UTF-8 length match its character",
          all(len(e["char"]) == 1 and e["codepoint"] == f"U+{ord(e['char']):04X}"
              and e["name"] == unicodedata.name(e["char"])
              and e["utf8_bytes"] == len(e["char"].encode("utf-8")) for _, e in entries))
    check("no character appears twice", len({e["char"] for _, e in entries}) == 433)

    def points(cat):
        return {ord(e["char"]) for e in cats[cat]["characters"]}
    check("tags: LANGUAGE TAG, the 95 ASCII mirrors and CANCEL TAG",
          points("tags") == {0xE0001, 0xE007F} | set(range(0xE0020, 0xE007F)))
    check("variation selectors: all 256, plus the four Mongolian ones",
          points("variation-selectors") == set(range(0xFE00, 0xFE10))
          | set(range(0xE0100, 0xE01F0)) | {0x180B, 0x180C, 0x180D, 0x180F})
    check("bidi: the nine controls the doc names and the three marks",
          points("bidi") == set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A))
          | {0x200E, 0x200F, 0x061C})
    check("every zero-width, tag, bidi and selector character is a format character "
          "(Cf) or a nonspacing mark (Mn), never a letter, digit or space",
          all(unicodedata.category(e["char"]) in ("Cf", "Mn") for name, e in entries
              if name != "lookalikes"))
    looks = cats["lookalikes"]["characters"]
    check("every lookalike names one ASCII letter and isn't ASCII itself",
          all(len(e["looks_like"]) == 1 and e["looks_like"].isascii()
              and e["looks_like"].isalpha() and not e["char"].isascii() for e in looks))
    tok = _demo_tok()
    check("every corpus character round-trips through the tokenizer, alone and in a word",
          _roundtrips(tok, [e["char"] for _, e in entries]
                      + ["pa" + e["char"] + "ss" for _, e in entries]))


def test_invisible_corpus_matches_its_schema():
    try:
        import jsonschema
    except ImportError:
        print("skip  the corpus against its schema: that needs `pip install jsonschema`")
        return
    data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    with open(os.path.join(data, "invisible-characters.schema.json"), encoding="ascii") as f:
        schema = json.load(f)
    with open(os.path.join(data, "invisible-characters.json"), encoding="ascii") as f:
        corpus = json.load(f)
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    check("the corpus matches its schema", validator.is_valid(corpus))

    def character(changed, category):
        return changed["categories"][category]["characters"][0]
    for what, break_it in (
            ("no version", lambda c: c.pop("version")),
            ("a version that isn't a whole number", lambda c: c.update(version="1")),
            ("a sixth category", lambda c: c["categories"].update(other=c["categories"]["tags"])),
            ("a missing category", lambda c: c["categories"].pop("bidi")),
            ("an extra field", lambda c: character(c, "tags").update(note="x")),
            ("two characters in one entry", lambda c: character(c, "tags").update(char="ab")),
            ("a codepoint without U+", lambda c: character(c, "tags").update(codepoint="E0001")),
            ("a bidi control without its kind", lambda c: character(c, "bidi").pop("kind")),
            ("a kind outside bidi", lambda c: character(c, "tags").update(kind="mark")),
            ("a lookalike of something that isn't a letter",
             lambda c: character(c, "lookalikes").update(looks_like="1"))):
        broken = copy.deepcopy(corpus)
        break_it(broken)
        check(f"the schema refuses {what}", not validator.is_valid(broken))


def test_checksums_catch_any_change_to_the_data():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data = os.path.join(tempfile.mkdtemp(), "data")
    shutil.copytree(os.path.join(root, "data"), data)

    def run(*args):
        done = subprocess.run([sys.executable, os.path.join(data, "checksums.py"), *args],
                              capture_output=True, text=True)
        return done.returncode, done.stdout
    check("the published files match SHA256SUMS", run() == (0, "every JSON file in data/ matches SHA256SUMS\n"))
    corpus = os.path.join(data, "invisible-characters.json")
    with open(corpus, "ab") as f:
        f.write(b"\n")
    check("one added byte is caught", run() == (1, "invisible-characters.json isn't the file SHA256SUMS lists\n"))
    check("--write lists the changed file, and then it matches", run("--write")[0] == 0 and run()[0] == 0)
    os.rename(corpus, os.path.join(data, "renamed.json"))
    check("a missing file and an unlisted one are caught",
          run() == (1, "invisible-characters.json isn't the file SHA256SUMS lists\n"
                       "renamed.json isn't the file SHA256SUMS lists\n"))


def test_a_star_import_gives_the_public_names():
    names = {}
    exec("from cleave import *", names)
    del names["__builtins__"]
    check("from cleave import * gives the six public names",
          sorted(names) == ["BPETokenizer", "REFERENCE_PRICES", "cost_estimate",
                            "explain_token", "stats", "token_breakdown"])


def test_the_version_is_the_same_everywhere():
    import cleave
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def read(name):
        with open(os.path.join(root, name), encoding="utf-8") as f:
            return f.read()
    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    check("pyproject.toml, the package, CITATION.cff and the changelog give one version",
          cleave.__version__ == version and f"\nversion: {version}\n" in read("CITATION.cff")
          and re.search(r"^## (\S+)", read("CHANGELOG.md"), re.M)[1] == version)


def test_roundtrip_lookalike_letters():
    tok = _demo_tok()
    pairs = [
        ("paypal", "p\u0430yp\u0430l"),       # Cyrillic a
        ("apple", "\u0430\u0440\u0440l\u0435"),  # Cyrillic a, er, ie
        ("google", "g\u03bf\u03bfgle"),       # Greek omicron
        ("admin", "\uff41\uff44\uff4d\uff49\uff4e"),  # fullwidth letters
        ("bold", "\U0001d41b\U0001d428\U0001d425\U0001d41d"),  # math bold
        ("i", "\u0131"),                      # dotless i
    ]
    check("lookalike letters round-trip",
          _roundtrips(tok, [s for pair in pairs for s in pair]))
    check("every lookalike encodes to different ids than the Latin word",
          all(tok.encode(latin) != tok.encode(fake) for latin, fake in pairs))


def test_roundtrip_emoji():
    tok = _demo_tok()
    cases = [
        "\U0001f469\u200d\U0001f469\u200d\U0001f467",  # family, joined by ZWJ
        "\U0001f44d\U0001f3fd",                        # thumbs up, skin tone
        "\U0001f1ec\U0001f1ed",                        # flag: two regional indicators
        "1\ufe0f\u20e3",                               # keycap: digit, VS16, enclosing keycap
        "\u2764\ufe0f vs \u2764",                      # heart with and without VS16
        "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",  # tag-sequence flag
        "ship it \U0001f680\U0001f680\U0001f680",
    ]
    check("emoji sequences round-trip", _roundtrips(tok, cases))


def test_roundtrip_combining_marks():
    import unicodedata
    tok = _demo_tok()
    nfc = "caf\u00e9"
    nfd = unicodedata.normalize("NFD", nfc)
    cases = [
        nfc, nfd,
        unicodedata.normalize("NFD", "Ti\u1ebfng Vi\u1ec7t"),  # stacked Vietnamese marks
        "Z\u0337\u0322\u031b\u0353a\u0338l\u0335g\u0336o\u0337",  # zalgo
        "\u0928\u092e\u0938\u094d\u0924\u0947",                # Devanagari, virama and vowel sign
        "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd",          # Hebrew with niqqud
    ]
    check("combining marks round-trip", _roundtrips(tok, cases))
    # No normalization happens: the two spellings of "cafe with an accent"
    # are different text, so they get different ids and each comes back as
    # itself. Python's \w doesn't match a combining mark, so the pre-tokenizer
    # cuts the accent away from its letter.
    check("NFC and NFD spellings encode differently",
          tok.encode(nfc) != tok.encode(nfd))
    check("the pre-tokenizer splits a combining mark from its base letter",
          _PAT.findall(nfd) == ["cafe", "\u0301"])


def test_roundtrip_mixed_scripts():
    tok = _demo_tok()
    cases = [
        "hello \u043c\u0438\u0440 \u4e16\u754c \u0645\u0631\u062d\u0628\u0627 \u05e9\u05dc\u05d5\u05dd",
        "\u6771\u4eacTokyo2026\u5e74",                 # CJK and Latin with no spaces
        "abc \u0661\u0662\u0663 123",                  # Arabic-Indic and ASCII digits
        "\u0645\u0631\u062d\u0628\u0627 world \u0645\u0631\u062d\u0628\u0627",  # RTL around LTR
        "\uc548\ub155 \u3053\u3093\u306b\u3061\u306f \u0928\u092e\u0938\u094d\u0924\u0947",
    ]
    check("mixed-script text round-trips", _roundtrips(tok, cases))


def test_lone_surrogate_is_rejected():
    # A Python str can hold a lone surrogate, but that isn't valid Unicode text
    # and has no UTF-8 form. Encoding it fails loudly instead of guessing.
    tok = _demo_tok()
    raised = False
    try:
        tok.encode("bad \ud800 text")
    except UnicodeEncodeError:
        raised = True
    check("a lone surrogate raises UnicodeEncodeError", raised)
    # In a special token it couldn't be decoded, and a saved pair of halves would load
    # as the one character they spell.
    for token in ("\ud800", "<end\udc00>", "\ud83d\ude00"):
        try:
            BPETokenizer([token])
            raised = False
        except UnicodeEncodeError:
            raised = True
        check(f"and so does the special token {token!r}", raised)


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
    # Why "never": training is greedy, so the smaller vocab's merges are the
    # first ones the larger vocab learned, and encoding applies the
    # lowest-ranked merge present first. The larger vocab therefore reaches the
    # smaller one's tokens before using any merge of its own, and each later
    # merge only joins two tokens into one.
    check("the smaller vocab's merges are the first ones the larger vocab learned",
          list(small.merges.items()) == list(big.merges.items())[:len(small.merges)])
    rng = random.Random(20261222)
    probes = []
    for i in range(300):
        start = rng.randrange(len(CORPUS))
        probes.append(CORPUS[start:start + rng.randrange(1, 200)] if i % 2 else
                      "".join(_random_scalar(rng, 0x10000) if rng.random() < 0.3 else rng.choice(" eatsh")
                              for _ in range(rng.randrange(1, 60))))
    check("on 300 seeded probes, in-domain slices and random text, the larger vocab "
          "never gives more tokens",
          all(len(big.encode(p)) <= len(small.encode(p)) for p in probes))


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


def test_special_token_listed_twice_has_one_id():
    tok = BPETokenizer(["<a>", "<b>", "<a>"]).train("xy" * 50, vocab_size=260)
    check("a special token listed twice gets one id", tok.specials == {"<a>": 256, "<b>": 257})
    check("that no merge has as well", tok.decode(tok.encode("xyxy<a>xy<b>")) == "xyxy<a>xy<b>")


def test_training_again_starts_over():
    again = BPETokenizer(["<|end|>"]).train("aaab aaab " * 9, vocab_size=263)
    again.train(CORPUS, vocab_size=300)
    once = BPETokenizer(["<|end|>"]).train(CORPUS, vocab_size=300)
    check("a tokenizer trained twice is the one its last text makes", vars(again) == vars(once))
    probe = "aaab the cat sat<|end|>"
    check("and still round-trips", again.decode(again.encode(probe)) == probe)
    for text, size in (("abab\ud800", 300), (None, 300), ("abab", 300.0)):
        try:
            again.train(text, vocab_size=size)
            failed = False
        except (UnicodeEncodeError, TypeError):
            failed = True
        check("a training that fails leaves the tokenizer as it was", failed and vars(again) == vars(once))


def test_a_save_that_fails_leaves_the_file_as_it_was():
    tok = BPETokenizer(["<end>"]).train("abab", vocab_size=258)
    path = tok.save(os.path.join(tempfile.mkdtemp(), "tok.json"))
    # JSON has no bytes, and UTF-8 has no half of a surrogate pair. `load` takes the second.
    for bad, error in (b"<end>", TypeError), ("\ud800", UnicodeEncodeError):
        tok.specials = {bad: 256}
        try:
            tok.save(path)
            failed = False
        except error:
            failed = True
        check(f"a save that fails on {bad!r} leaves the file as it was",
              failed and BPETokenizer.load(path).specials == {"<end>": 256})


def test_save_load_random_tokenizers():
    rng = random.Random(25)
    pieces = ["a", "b", "ab", " ", "\n", "\u00e9", "\U0001f680", "\u200b", '"', "\\", "<|end|>", "'s"]
    path = os.path.join(tempfile.mkdtemp(), "tok.json")
    texts = lambda of, most: "".join(rng.choices(of, k=rng.randint(1, most)))
    same = []
    for _ in range(300):
        specials = [texts(pieces, 3) for _ in range(rng.randint(0, 4))]
        tok = BPETokenizer(specials)
        for _ in range(rng.randint(0, 2)):
            tok.train(texts(pieces, 60), vocab_size=260 + rng.randint(0, 20))
        back = BPETokenizer.load(tok.save(path))
        text = texts(pieces + specials, 40)
        ids = tok.encode(text)
        same.append(vars(back) == vars(tok) and back.encode(text) == ids and back.decode(ids) == text)
    check("300 random tokenizers come back from their files as they were", all(same) and len(same) == 300)


def test_encode_decode_identity_stress():
    # train once, verify identity across many slices of the corpus
    tok = BPETokenizer(); tok.train(CORPUS, vocab_size=450)
    ok = True
    for i in range(0, len(CORPUS) - 40, 37):
        s = CORPUS[i:i + 40]
        if tok.decode(tok.encode(s)) != s:
            ok = False; break
    check("encode->decode is identity across many corpus slices", ok)


# --------------------------------------------------------------------------
# Added: edge cases, error paths, and the analyze/corpus/export_html layers.
# Expected values are derived from the code/formulas, never hardcoded to a
# specific trained vocab, so they don't drift when the corpus/merges change.
# --------------------------------------------------------------------------

def test_train_below_floor_raises_and_names_floor():
    # A fresh tokenizer has no specials, so the floor is exactly 256 bytes.
    tok = BPETokenizer()
    raised = False
    message = ""
    try:
        tok.train("hello world", vocab_size=255)
    except ValueError as exc:
        raised = True
        message = str(exc)
    check("train(vocab_size below floor) raises ValueError", raised)
    # The floor equals _merge_base; the message must name it so the caller knows
    # the minimum. We compute the expected floor rather than hardcoding 256.
    check("floor-error message names the floor value",
          str(tok._merge_base) in message)


def test_token_str_special_and_byte_branches():
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train(CORPUS, vocab_size=300)
    # special-id branch -> the reserved string, verbatim
    special_id = tok.specials["<|endoftext|>"]
    check("token_str(special id) returns the special string",
          tok.token_str(special_id) == "<|endoftext|>")
    # byte-id branch -> the decoded single byte
    check("token_str(byte id) decodes that byte", tok.token_str(ord("a")) == "a")
    # merged-id branch -> the concatenated decoded bytes of the merge.
    # Pick any learned merge and confirm token_str equals its vocab bytes decoded.
    if tok.merges:
        merged_id = next(iter(tok.merges.values()))
        expected = tok.vocab[merged_id].decode("utf-8", errors="replace")
        check("token_str(merged id) decodes the merged bytes",
              tok.token_str(merged_id) == expected)


def test_non_utf8_aligned_token_shows_replacement_char():
    # Byte 0x80 is a UTF-8 continuation byte with no lead byte -> not decodable
    # on its own. token_str must not crash; it yields U+FFFD ("replacement char").
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    shown = tok.token_str(0x80)
    check("token_str(0x80) yields the replacement char", shown == "�")
    # BYTE-COUNT SEMANTICS: the reported byte count is the token's TRUE raw byte
    # length (how many underlying bytes the id maps to), independent of how it
    # renders. token_bytes(0x80) is a single raw byte, so the count is 1, even
    # though the U+FFFD display glyph would be 3 UTF-8 bytes. The display still
    # shows "�"; only the COUNT is corrected to the real byte length.
    entry = {"id": 0x80, "text": shown, "bytes": len(tok.token_bytes(0x80))}
    check("single-byte token reports its 1 true raw byte (not 3 from display)",
          entry["bytes"] == 1 and entry["bytes"] == len(tok.vocab[0x80]))


def test_decode_replacement_char_guard_on_lone_lead_byte():
    # A lone lead byte (e.g. 0xC3 starts a 2-byte sequence) is an incomplete
    # UTF-8 sequence. decode's errors="replace" guard turns it into U+FFFD
    # instead of raising UnicodeDecodeError.
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    out = tok.decode([0xC3])
    check("decode([lone lead byte]) returns replacement char, no crash",
          out == "�")


def test_decode_out_of_range_id_raises_valueerror():
    # decode() rejects an id it never minted with a CLEAR ValueError that names
    # the offending id, not a raw KeyError from the vocab lookup. (This guards
    # bogus *ids*; genuinely undecodable *bytes* still get errors="replace".)
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    raised = False
    message = ""
    try:
        tok.decode([10 ** 9])
    except ValueError as exc:
        raised = True
        message = str(exc)
    check("decode([out-of-range id]) raises ValueError", raised)
    check("ValueError names the offending id", str(10 ** 9) in message)
    for specials, last in (([], 255), (["<a>", "<b>"], 257)):
        try:
            BPETokenizer(specials).decode([999])
            message = ""
        except ValueError as exc:
            message = str(exc)
        check(f"and the valid ids, special tokens included: 0 to {last}", message.endswith(f"valid ids are 0..{last}"))


def test_zero_merge_boundary_still_roundtrips():
    # vocab_size == _merge_base means zero merges: pure byte-level tokenizer.
    tok = BPETokenizer()
    tok.train("hello world, the cat sat", vocab_size=256)
    num_merges = 256 - tok._merge_base
    check("vocab_size==256 yields zero merges", num_merges == 0)
    check("no merges were learned", tok.merges == {})
    probe = "café 🚀 the cat\tsat\n"
    check("byte-only tokenizer still round-trips losslessly",
          tok.decode(tok.encode(probe)) == probe)
    # With zero merges, every token is a raw byte, so token count == byte count.
    check("zero-merge token count equals UTF-8 byte count",
          len(tok.encode(probe)) == len(probe.encode("utf-8")))


def test_empty_input_guards_no_zero_division():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    check("compression_ratio('') returns 0.0", tok.compression_ratio("") == 0.0)
    s = analyze.stats(tok, "")
    check("stats('') tokens==0", s["tokens"] == 0)
    check("stats('') bytes_per_token guarded to 0.0", s["bytes_per_token"] == 0.0)
    check("stats('') chars_per_token guarded to 0.0", s["chars_per_token"] == 0.0)


def test_token_breakdown_and_stats_count_right():
    tok = BPETokenizer(["<end>"]).train("ab" * 9, vocab_size=258)      # one merge: "ab" is 257
    check("a breakdown gives each token's id, text and size, in order",
          analyze.token_breakdown(tok, "ab\u00e9<end>") == [
              {"id": 257, "text": "ab", "bytes": 2},
              {"id": 0xC3, "text": "\ufffd", "bytes": 1},       # half of the \u00e9: one byte, though \ufffd is three
              {"id": 0xA9, "text": "\ufffd", "bytes": 1},
              {"id": 256, "text": "<end>", "bytes": 5}])
    check("stats counts tokens, characters and bytes, and divides them to two decimals",
          analyze.stats(tok, "abab\u00e9xyz") == {"tokens": 7, "characters": 8, "bytes": 9,
                                              "bytes_per_token": 1.29, "chars_per_token": 1.14})


def test_compression_ratio_and_vocab_size_are_exact():
    tok = BPETokenizer(["<end>", "<pad>"]).train("ab" * 9, vocab_size=259)
    check("four bytes in two tokens is a ratio of 2", tok.compression_ratio("abab") == 2)
    check("the vocabulary is 256 bytes, two special tokens and a merge", tok.vocab_size == 259)


def test_training_leaves_special_tokens_out():
    tok = BPETokenizer(["<end>"]).train("<end>" * 50 + "ab", vocab_size=300)
    check("nothing in a special token's own text is merged", tok.merges == {(ord("a"), ord("b")): 257})


def test_verbose_training_prints_the_first_merges_and_every_fiftieth():
    printed = _printed(lambda: BPETokenizer().train(SAMPLE_CORPUS, vocab_size=358, verbose=True))
    quiet = BPETokenizer().train(SAMPLE_CORPUS, vocab_size=358)
    merges = list(quiet.merges.items())
    check("verbose training prints merges 0 to 4, 50 and 100, with their pair and id",
          [line.split("  (")[0] for line in printed] ==
          [f"  merge {i:4d}: {merges[i][0]} -> {merges[i][1]}" for i in (0, 1, 2, 3, 4, 50, 100)])
    line, = _printed(lambda: BPETokenizer().train("ab" * 7, vocab_size=257, verbose=True))
    check("and the text and count of each", line.endswith("('ab', count 7)"))


def test_demo_shows_what_the_tokenizer_does():
    out = _printed(demo.main)
    tok = BPETokenizer(["<|endoftext|>"]).train(SAMPLE_CORPUS, vocab_size=512)
    after = lambda start: next(line[len(start):] for line in out if line.startswith(start))
    sample = ast.literal_eval(after("Tokenizing: "))
    ids = tok.encode(sample)
    check("the demo prints the vocabulary's size and parts",
          after("final vocab size: ") == "512 (256 bytes + 1 special + 255 merges)")
    check("each token of the sample, and its id",
          after("segmented: ") == "|".join(map(tok.token_str, ids)) and after("token ids: ") == str(ids))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "README.md"), encoding="utf-8") as f:
        pieces, numbers = f.read().split("```text\n")[1].split("\n```")[0].split("\n")
    check("the README shows how it starts", after("segmented: ").startswith(pieces + "|")
          and after("token ids: ").startswith(f"[{numbers},") and pieces.count("|") == numbers.count(","))
    check("the counts", f"{len(ids)} tokens, {len(sample)} chars, {len(sample.encode())} bytes "
                        f"({round(len(sample.encode()) / len(ids), 2)} bytes/token)" in out)
    check("a price for each reference point", sum(" $0.0" in line for line in out) == len(analyze.REFERENCE_PRICES))
    top = next(i for i, line in enumerate(out) if line.startswith("How token "))
    tree = out[top + 2:out.index("", top)]
    root = int(tree[0].split()[1])
    leaves = bytes(int(line.split("(byte token ")[1][:-1]) for line in tree if "byte token" in line)
    check("how a merged token was built, down to its bytes, each level further in",
          root in tok.merges.values() and leaves == tok.token_bytes(root) and len(leaves) > 1
          and [len(line) - len(line.lstrip()) for line in tree][:2] == [0, 3])
    check("and that three texts come back the same", [line.split("?")[1].strip() for line in out if "original ?" in line]
          == ["True"] * 3)


def test_overlapping_specials_prefer_longest():
    # "<|end|>" is not a substring of "<|endoftext|>", but the split is still
    # longest-first, so "<|endoftext|>" must resolve to ITS single id, and the
    # shorter special's id must not appear.
    tok = BPETokenizer(special_tokens=["<|end|>", "<|endoftext|>"])
    tok.train(CORPUS, vocab_size=300)
    long_id = tok.specials["<|endoftext|>"]
    short_id = tok.specials["<|end|>"]
    ids = tok.encode("a<|endoftext|>b")
    check("longest special resolves to its single id exactly once",
          ids.count(long_id) == 1)
    check("shorter overlapping special is not emitted", short_id not in ids)
    check("overlapping-specials text round-trips",
          tok.decode(ids) == "a<|endoftext|>b")


def test_explain_token_byte_leaf_and_merged_tree():
    # Byte id -> a leaf (children is None).
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    leaf = analyze.explain_token(tok, ord("a"))
    check("explain_token(byte id) has children None", leaf["children"] is None)
    check("explain_token(byte id) reports its text", leaf["text"] == "a")

    # Merged id -> a nested tree that bottoms out at byte tokens. Build a corpus
    # that DETERMINISTICALLY forces a 2-level merge: (a,b)->256 then (256,256)->257.
    nested_tok = BPETokenizer()
    nested_tok.train("abab " * 100, vocab_size=258)
    top_id = max(nested_tok.merges.values())
    tree = analyze.explain_token(nested_tok, top_id)

    def validate(node, depth):
        if node["children"] is None:
            # a leaf must be a raw byte token
            check(f"explain_token leaf {node['id']} is a byte token (<256)",
                  0 <= node["id"] < 256)
            return depth
        check(f"explain_token node {node['id']} has exactly 2 children",
              len(node["children"]) == 2)
        return max(validate(node["children"][0], depth + 1),
                   validate(node["children"][1], depth + 1))

    max_depth = validate(tree, 0)
    check("merged token expands into a multi-level tree", max_depth >= 2)


def test_cost_estimate_default_and_custom_prices():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    text = "the cat sat on the mat and the dog sat"
    n_tokens = len(tok.encode(text))

    default = analyze.cost_estimate(tok, text)
    check("default cost_estimate uses REFERENCE_PRICES labels",
          set(default.keys()) == set(analyze.REFERENCE_PRICES.keys()))
    # dollars == n_tokens / 1e6 * rate, rounded to 6dp: computed, not hardcoded.
    ok_default = all(
        default[label] == round(n_tokens / 1_000_000 * rate, 6)
        for label, rate in analyze.REFERENCE_PRICES.items())
    check("default cost matches n_tokens/1e6*rate formula", ok_default)

    custom = analyze.cost_estimate(tok, text, prices={"flat ($2/M)": 2.0})
    check("custom prices dict is honored (only its labels present)",
          set(custom.keys()) == {"flat ($2/M)"})
    check("custom cost matches the formula",
          custom["flat ($2/M)"] == round(n_tokens / 1_000_000 * 2.0, 6))
    million = analyze.cost_estimate(types.SimpleNamespace(encode=lambda text: range(1_000_000)), text)
    check("a million tokens cost the price in the label",
          len(million) == 3 and all(f"(~${dollars:g}/M)" in label for label, dollars in million.items()))


def test_save_load_no_merges_restores_state():
    # A tokenizer with a special but ZERO merges still round-trips through disk,
    # restoring _merge_base and casting the special ids back to int.
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train("hello world", vocab_size=257)  # _merge_base 257 -> 0 merges
    check("precondition: no merges were learned", tok.merges == {})
    p = os.path.join(tempfile.mkdtemp(), "nomerge.json")
    tok.save(p)
    reloaded = BPETokenizer.load(p)
    check("reloaded no-merge tokenizer has empty merges", reloaded.merges == {})
    check("reloaded _merge_base restored from file",
          reloaded._merge_base == tok._merge_base == 257)
    check("reloaded specials preserved",
          reloaded.specials == {"<|endoftext|>": 256})
    check("reloaded special ids are ints",
          all(isinstance(v, int) for v in reloaded.specials.values()))
    probe = "hi <|endoftext|> bye"
    check("no-merge tokenizer still round-trips after reload",
          reloaded.decode(reloaded.encode(probe)) == probe)


def test_sample_corpus_roundtrips_and_has_unicode():
    tok = BPETokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=320)
    check("SAMPLE_CORPUS round-trips losslessly",
          tok.decode(tok.encode(SAMPLE_CORPUS)) == SAMPLE_CORPUS)
    check("SAMPLE_CORPUS contains its multilingual markers",
          "café" in SAMPLE_CORPUS and "Москва" in SAMPLE_CORPUS
          and "東京" in SAMPLE_CORPUS)


def test_build_html_smoke():
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train(CORPUS, vocab_size=300)
    html = build_html(tok)
    check("build_html returns a str", isinstance(html, str))
    check("build_html output is a full HTML document",
          html.startswith("<!DOCTYPE html>"))
    check("build_html substitutes the data placeholder",
          "/*__DATA__*/" not in html)


def test_export_writes_the_page_for_the_built_in_corpus():
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            printed = _printed(export_html.main)
            with open("cleave_tokenizer.html", encoding="utf-8") as f:
                page = f.read()
            size = os.path.getsize("cleave_tokenizer.html")
        finally:
            os.chdir(here)
    tok = BPETokenizer(["<|endoftext|>"]).train(SAMPLE_CORPUS, vocab_size=512)
    check("cleave_tokenizer.html is the page for the built-in corpus", page == build_html(tok))
    check("and its size is what it says",
          os.linesep != "\n" or f"wrote cleave_tokenizer.html ({size / 1024:.0f} KB, " in printed[-1])


# --------------------------------------------------------------------------
# GPT-2's merges. tests/gpt2_against_tiktoken.py compares every id with OpenAI's
# own tokenizer. These need no download: they use the file's first ten merges.
# --------------------------------------------------------------------------

_FIRST_MERGES = ("#version: 0.2\n\u0120 t\n\u0120 a\nh e\ni n\nr e\no n\n\u0120t he\n"
                 "e r\n\u0120 s\na t\n")


def _gpt2_tokenizer(merges=_FIRST_MERGES):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "merges.bpe")
        with open(path, "w", encoding="utf-8") as f:
            f.write(merges)
        return GPT2Tokenizer.load(path)


def test_gpt2_ids_are_the_published_ones():
    tok = _gpt2_tokenizer()
    check("single bytes have GPT-2's ids, with the printable ones first",
          tok.encode("!~\n ") == [0, 93, 198, 220] and tok.encode("\u00e9") == [127, 102])
    check("the first merges have ids from 256 up",
          tok.encode(" the hat") == [262, 220, 71, 265] and tok.encode("the") == [83, 258])
    check("every byte has one id, and it stands for that byte",
          sorted(tok.vocab[i] for i in range(256)) == [bytes([b]) for b in range(256)])
    text = "  don't\u2028<|endoftext|> \U0001f469\u200d\U0001f467 \x00\x1c"
    ids = tok.encode(text)
    check("<|endoftext|> comes after the last merge and the text comes back",
          ids.count(tok.vocab_size - 1) == 1 and tok.decode(ids) == text)


def test_gpt2_splits_text_the_way_gpt2_does():
    for text, pieces in {
        "it's 2nd  time": ["it", "'s", " 2", "nd", " ", " time"],        # digits apart from letters
        "x\n\n y  ": ["x", "\n\n", " y", "  "],
        "IT'S the _dog_": ["IT", "'", "S", " the", " _", "dog", "_"],     # only lower-case endings
        "\u00bd\u0967 \u0915\u094d": ["\u00bd\u0967", " \u0915", "\u094d"],     # a mark isn't a letter
        "a\x1cb\x85\u200bc": ["a", "\x1c", "b", "\x85", "\u200b", "c"],      # U+001C isn't a space here
    }.items():
        check(f"GPT-2's pieces of {text!r}", split_pattern().findall(text) == pieces)


def test_gpt2_vocabulary_is_fixed():
    tok = _gpt2_tokenizer()
    for what, call in {"trained": lambda: tok.train("text", 300), "saved": lambda: tok.save("x.json"),
                       "exported": lambda: build_html(tok)}.items():
        try:
            call()
            refused = False
        except TypeError as error:
            refused = "GPT-2" in str(error)
        check(f"GPT-2's tokenizer can't be {what}", refused)


def test_a_file_that_isnt_gpt2s_merges_is_refused():
    for name, merges in {"a pair of unknown tokens": "ab c\n", "a line of three": "a b c\n",
                         "a line of one": "a\n"}.items():
        try:
            _gpt2_tokenizer(merges)
            refused = False
        except ValueError as error:
            refused = "isn't a file of GPT-2 merges" in str(error)
        check(f"a merges file with {name} is refused", refused)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "merges.bpe")
        with open(path, "w", encoding="utf-8") as f:
            f.write(_FIRST_MERGES)
        try:
            fetch_merges(path)
            refused = False
        except ValueError as error:
            refused = "SHA-256" in str(error)
        check("a file with other merges isn't taken for GPT-2's", refused)


def _skip(reason):
    """Skip visibly: through pytest when it's the runner, else print SKIP."""
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)
    print(f"SKIP  {reason}")


def test_exported_js_encoder_matches_python():
    # The exported page re-implements encode() in JavaScript. Run that code
    # under node and compare its ids with the Python encoder's. The probes put
    # every character Python's \s matches, plus U+FEFF (which JavaScript's \s
    # matches and Python's doesn't), where a different split changes the ids.
    node = shutil.which("node")
    if node is None:
        _skip("node is not installed, so the exported JS can't be run")
        return
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train(SAMPLE_CORPUS, vocab_size=512)
    html = build_html(tok)
    marker = "// ---- render ----"
    check("exported page has the encoder before its render code", marker in html)
    script = html.split("<script>", 1)[1].split(marker, 1)[0]

    whitespace = [chr(c) for c in range(0x3001) if re.match(r"\s", chr(c))]
    probes = []
    for w in whitespace + ["\ufeff"]:
        probes += [f"x{w} word", f"!{w}?", f"{w} word", f"a{w}{w}b"]
    probes += [
        "the cat sat on the mat", "caf\u00e9 cafe\u0301", "pass\u200bword",
        "p\u0430yp\u0430l", "\U0001f469\u200d\U0001f469\u200d\U0001f467 1\ufe0f\u20e3",
        "hello \u043c\u0438\u0440 \u4e16\u754c", "<|endoftext|> after a special",
        "don't we'll they're", "", "   ",
        "constructor", "toString", "__proto__",  # names every JavaScript object has
    ]

    path = os.path.join(tempfile.mkdtemp(), "encode.js")
    with open(path, "w", encoding="utf-8") as f:
        f.write(script)
        f.write("\nconst cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
                "process.stdout.write(JSON.stringify(cases.map(encode)));\n")
    run = subprocess.run([node, path], input=json.dumps(probes), capture_output=True,
                         text=True, encoding="utf-8", timeout=60, check=True)
    js_ids = json.loads(run.stdout)
    mismatched = [p for p, ids in zip(probes, js_ids) if ids != tok.encode(p)]
    for p in mismatched:
        print(f"    JS and Python ids differ on {p!r}")
    check(f"exported JS encoder gives Python's ids on all {len(probes)} probes",
          len(js_ids) == len(probes) and not mismatched)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        try:
            fn()
        except AssertionError:
            # check() already printed FAIL and incremented _FAIL before raising;
            # swallow here so the remaining tests still run and we don't double-count.
            pass
        except Exception as exc:  # a test that blew up for a non-check reason
            _FAIL += 1
            print(f"FAIL  {fn.__name__} (unexpected error: {exc!r})")
    print(f"\n{_PASS}/{_PASS + _FAIL} tests passed.")
    sys.exit(1 if _FAIL else 0)
