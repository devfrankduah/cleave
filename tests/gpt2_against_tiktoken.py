"""Checks that cleave gives GPT-2's token ids, by comparing it with tiktoken, OpenAI's
own tokenizer.

    pip install tiktoken
    python tests/gpt2_against_tiktoken.py           two or three minutes
    python tests/gpt2_against_tiktoken.py --large   downloads 91 MB and compares 260 MB
                                                    of text too, in about 8 minutes

Which characters are letters depends on the version of Unicode, and Python and tiktoken
can have different ones. The first check finds every character they disagree on. A text
whose ids differ passes only if they agree once those characters are taken out. For any
other difference this prints where it is and exits with 1. CI runs the short one.
"""

import argparse
import hashlib
import pathlib
import random
import sys
import tarfile
import tempfile
import time
import unicodedata
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cleave.gpt2 import END_OF_TEXT, GPT2Tokenizer, fetch_merges

# Each file, its SHA-256, and what's read from it.
LARGE = {
    "the first 100 MB of the English Wikipedia, with its markup": (
        "https://mattmahoney.net/dc/enwik8.zip",
        "547994d9980ebed1288380d652999f38a14fe291a6247c157c3d33d4932534bc", ("enwik8",)),
    "2,009 sentences in each of 204 languages (FLORES-200)": (
        "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
        "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6", (".dev", ".devtest")),
    "the source code of Python 3.13.9": (
        "https://www.python.org/ftp/python/3.13.9/Python-3.13.9.tgz",
        "c4c066af19c98fb7835d473bebd7e23be84f6e9874d47db9e39a68ee5d0ce35c",
        (".py", ".c", ".h", ".rst", ".txt")),
}


def first_difference(ours, theirs):
    return next((i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b),
                min(len(ours), len(theirs)))


def valid_code_points():
    return (chr(code) for code in range(0x110000) if not 0xD800 <= code < 0xE000)


def disagreements(ours, theirs):
    """The characters that only one of the two takes for a letter or a number. After one
    of those, `'s` is a piece of its own. After anything else, the apostrophe isn't."""
    return [c for c in valid_code_points() if ours.encode(c + "'s") != theirs.encode(c + "'s")]


def as_ranges(characters):
    ranges = []
    for code in map(ord, characters):
        if ranges and ranges[-1][1] == code - 1:
            ranges[-1][1] = code
        else:
            ranges.append([code, code])
    return ", ".join(f"U+{a:04X}" if a == b else f"U+{a:04X} to U+{b:04X}" for a, b in ranges)


class Comparison:
    def __init__(self, ours, theirs, unknown):
        self.ours, self.theirs, self.failed = ours, theirs, 0
        self.unknown = dict.fromkeys(map(ord, unknown))

    def explained(self, text):
        """Do the two agree on this text without the characters they disagree on?"""
        rest = text.translate(self.unknown)
        return rest != text and self.ours.encode(rest) == self.theirs.encode(rest, allowed_special="all")

    def same(self, name, texts):
        """Compares every text, and prints one line for all of them."""
        start, size, tokens, different, explained = time.time(), 0, 0, [], 0
        for text in texts:
            mine = self.ours.encode(text)
            reference = self.theirs.encode(text, allowed_special="all")
            size += len(text.encode("utf-8"))
            tokens += len(reference)
            if self.ours.decode(mine) != text:
                different.append((text, -1))
            elif mine != reference:
                if self.explained(text):
                    explained += 1
                else:
                    different.append((text, first_difference(mine, reference)))
        self.failed += len(different)
        print(f"{'FAIL' if different else 'same'}  {tokens:>11,} tokens  {size:>11,} bytes  "
              f"{time.time() - start:5.1f} s  {name}"
              + (f" ({explained} differ only by those characters)" if explained else ""), flush=True)
        for text, at in different[:5]:
            print(f"      {len(text):,} characters, first differs at token {at}: {text[:60]!r}")


def every_code_point():
    """Each valid code point beside letters, digits, punctuation, spaces and itself."""
    for c in valid_code_points():
        yield f"a{c}a 1{c}1 {c} !{c}!  {c}{c}  {c}\n"


def random_texts(count, seed=0):
    """Short strings that change kind often, where a wrong split would show."""
    rng = random.Random(seed)
    spaces = "    \t\n\r\x0b\x0c\x1c\x1f\x85\xa0\u1680\u2003\u2028\u202f\u3000\u200b\ufeff"
    words = ["don't", "we'LL", "'s", "'S", "’s", "it'd've", "naïve", "Straße", "12,345.67", "½",
             "٣", "Ⅻ", "मानक", "e\u0301", "日本語", "👩‍👩‍👧", "_x_", "----", "https://", END_OF_TEXT,
             "<|endoftext", "\x00", "\u0378"]
    for _ in range(count):
        text = []
        for _ in range(rng.randrange(1, 14)):
            kind = rng.random()
            if kind < 0.35:
                text.append("".join(rng.choices(spaces, k=rng.randrange(1, 5))))
            elif kind < 0.8:
                text.append(rng.choice(words))
            else:
                code = rng.randrange(rng.choice([0x80, 0x800, 0x10000, 0x110000]))
                text.append("" if 0xD800 <= code < 0xE000 else chr(code))
        yield "".join(text)


def repository_files():
    for path in sorted(ROOT.glob("**/*")):
        if path.suffix in {".md", ".py", ".json", ".toml", ".cff"} and ".venv" not in path.parts:
            yield path.read_text(encoding="utf-8")


def large_texts(url, sha256, endings, folder):
    archive = folder / url.rsplit("/", 1)[1]
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=300) as response:
        archive.write_bytes(response.read())
    found = hashlib.sha256(archive.read_bytes()).hexdigest()
    if found != sha256:
        raise ValueError(f"{url} has changed: its SHA-256 is {found}")
    # The members are read in memory and never written out.
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as opened:
            for name in opened.namelist():
                if name.endswith(endings):
                    yield opened.read(name).decode("utf-8")
    else:
        with tarfile.open(archive) as opened:
            for member in opened:
                if member.isfile() and member.name.endswith(endings):
                    try:
                        yield opened.extractfile(member).read().decode("utf-8")
                    except UnicodeDecodeError:
                        pass        # a few of Python's own test files aren't UTF-8 on purpose


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--large", action="store_true", help="also compare 260 MB of real text")
    parser.add_argument("--merges", help="GPT-2's merges file, if you have it already")
    args = parser.parse_args()
    import tiktoken

    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        ours = GPT2Tokenizer.load(fetch_merges(args.merges or folder / "merges.bpe"))
        theirs = tiktoken.get_encoding("gpt2")
        print(f"tiktoken {tiktoken.__version__}, Python {sys.version.split()[0]} with Unicode "
              f"{unicodedata.unidata_version}")
        assert ours.vocab_size == theirs.n_vocab == 50257
        for i in range(theirs.n_vocab):
            assert ours.token_bytes(i) == theirs.decode_single_token_bytes(i), i
        print("same  all 50,257 tokens stand for the same bytes")

        unknown = disagreements(ours, theirs)
        print(f"note  {len(unknown):,} characters are letters or numbers to only one of the two"
              + (f": {as_ranges(unknown)}" if unknown else ""))
        compare = Comparison(ours, theirs, unknown)
        compare.same("every valid code point, in eight places", every_code_point())
        compare.same("200,000 random strings", random_texts(200_000))
        compare.same("this repository's own files", repository_files())
        if args.large:
            for name, (url, sha256, endings) in LARGE.items():
                compare.same(name, large_texts(url, sha256, endings, folder))
    if compare.failed:
        print(f"{compare.failed} texts got different ids")
        return 1
    print("every id is the same" + (", apart from texts with those characters" if unknown else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
