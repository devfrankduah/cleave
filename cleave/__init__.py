"""
Cleave -- a byte-level BPE tokenizer, built from scratch in pure Python.

The tokenizer layer of the LLM stack: turn text into tokens and back, with a
provably lossless round-trip on any Unicode. Zero dependencies -- not even
NumPy -- so it deploys anywhere.

    from cleave import BPETokenizer
    tok = BPETokenizer()
    tok.train(open("corpus.txt").read(), vocab_size=1024)
    ids = tok.encode("hello 🌍")
    assert tok.decode(ids) == "hello 🌍"     # always true, by construction

Companion tools:
    from cleave.analyze import stats, cost_estimate, token_breakdown
"""

from .bpe import BPETokenizer
from .analyze import (token_breakdown, stats, cost_estimate, explain_token,
                      REFERENCE_PRICES)

__version__ = "0.1.0"
__all__ = [
    "BPETokenizer",
    "token_breakdown", "stats", "cost_estimate", "explain_token",
    "REFERENCE_PRICES",
]
