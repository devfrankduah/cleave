"""
analyze.py -- the practical layer on top of the tokenizer.

These are the things you actually reach for a tokenizer tool to do: count tokens,
see how efficiently text compresses, estimate what a prompt costs across
different price points, and get a token-by-token breakdown for display. All pure
functions over a trained BPETokenizer.
"""

from __future__ import annotations


def token_breakdown(tok, text):
    """Return a list of {id, text, bytes} for each token, in order -- the data a
    UI needs to render colored token segmentation."""
    out = []
    for tid in tok.encode(text):
        out.append({
            "id": tid,
            "text": tok.token_str(tid),
            # TRUE raw byte length of the token, not the byte length of its
            # display string. A sub-character token (e.g. the raw byte 0x80)
            # renders as U+FFFD -- 3 UTF-8 bytes -- but is really 1 byte.
            "bytes": len(tok.token_bytes(tid)),
        })
    return out


def stats(tok, text):
    """Headline numbers for a piece of text."""
    n_tokens = len(tok.encode(text))
    n_bytes = len(text.encode("utf-8"))
    n_chars = len(text)
    return {
        "tokens": n_tokens,
        "characters": n_chars,
        "bytes": n_bytes,
        "bytes_per_token": round(n_bytes / n_tokens, 2) if n_tokens else 0.0,
        "chars_per_token": round(n_chars / n_tokens, 2) if n_tokens else 0.0,
    }


# A few representative price points ($ per 1M input tokens). These are just
# illustrative reference numbers so the tool can show "what would this cost";
# they aren't live and will drift, so treat them as ballpark, not gospel.
REFERENCE_PRICES = {
    "budget (~$0.15/M)": 0.15,
    "mid (~$3/M)": 3.00,
    "frontier (~$15/M)": 15.00,
}


def cost_estimate(tok, text, prices=None):
    """Estimate input cost of `text` at several price points.
    Returns {label: dollars}. Purely a function of the token count."""
    prices = prices or REFERENCE_PRICES
    n = len(tok.encode(text))
    return {label: round(n / 1_000_000 * per_million, 6)
            for label, per_million in prices.items()}


def explain_token(tok, token_id):
    """Show how a merged token was built, by walking its merge back to bytes.
    Returns a nested structure: a leaf is a byte, a node is [left, right]. Great
    for a 'why is this one token' view in the UI."""
    # invert merges: new_id -> (left_id, right_id)
    children = {nid: pair for pair, nid in tok.merges.items()}

    def build(tid):
        if tid in children:
            a, b = children[tid]
            return {"id": tid, "text": tok.token_str(tid),
                    "children": [build(a), build(b)]}
        return {"id": tid, "text": tok.token_str(tid), "children": None}

    return build(token_id)
