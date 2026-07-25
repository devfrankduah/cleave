"""
demo.py -- train a tokenizer on the built-in corpus and show what it does.

    python -m cleave.demo

Prints: training progress, a token-by-token breakdown of a sample string, the
headline stats, an illustrative cost estimate, and the merge tree that built one
multi-character token (so you can see BPE's fusion in reverse).
"""

from __future__ import annotations

from .bpe import BPETokenizer
from .corpus import SAMPLE_CORPUS
from .analyze import token_breakdown, stats, cost_estimate, explain_token


def _render_tree(node, indent=0):
    pad = "   " * indent
    if node["children"] is None:
        print(f"{pad}└─ {node['text']!r}  (byte token {node['id']})")
    else:
        print(f"{pad}token {node['id']}  = {node['text']!r}")
        for c in node["children"]:
            _render_tree(c, indent + 1)


def main():
    print("=" * 64)
    print("Training a byte-level BPE tokenizer on the built-in corpus")
    print("=" * 64)
    tok = BPETokenizer(special_tokens=["<|endoftext|>"])
    tok.train(SAMPLE_CORPUS, vocab_size=512, verbose=True)
    print(f"\nfinal vocab size: {tok.vocab_size} "
          f"(256 bytes + 1 special + {len(tok.merges)} merges)\n")

    sample = "The model reads tokens, not text. café 🚀 {\"count\": 42}"
    print("=" * 64)
    print("Tokenizing:", repr(sample))
    print("=" * 64)
    pieces = token_breakdown(tok, sample)
    # show the segmentation with visible boundaries
    print("segmented: " + "|".join(p["text"] for p in pieces))
    print(f"token ids: {[p['id'] for p in pieces]}\n")

    s = stats(tok, sample)
    print(f"{s['tokens']} tokens, {s['characters']} chars, {s['bytes']} bytes "
          f"({s['bytes_per_token']} bytes/token)\n")

    print("illustrative input cost (reference price points, not live):")
    for label, dollars in cost_estimate(tok, sample).items():
        print(f"  {label:22s} ${dollars:.6f}")

    # find a multi-character merged token and show how it was built
    merged = [p["id"] for p in pieces if p["id"] >= 256 and len(p["text"]) > 1]
    if merged:
        print("\n" + "=" * 64)
        tid = merged[0]
        print(f"How token {tid} ({tok.token_str(tid)!r}) was built, merge by merge:")
        print("=" * 64)
        _render_tree(explain_token(tok, tid))

    print("\n" + "=" * 64)
    print("Lossless check")
    print("=" * 64)
    for probe in ["hello world", "café 日本 🚀", sample]:
        ok = tok.decode(tok.encode(probe)) == probe
        print(f"  decode(encode({probe[:28]!r:30})) == original ?  {ok}")


if __name__ == "__main__":
    main()
