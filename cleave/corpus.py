"""
corpus.py -- a small, self-contained training corpus so Cleave works out of the
box with nothing to download. It mixes prose, code-ish text, punctuation, and a
little non-English so the learned merges are reasonably varied. Swap in your own
text for a real tokenizer; this is just enough to demo the mechanics.
"""

SAMPLE_CORPUS = """
The quick brown fox jumps over the lazy dog. A wizard's job is to vex chumps
quickly in fog. Pack my box with five dozen liquor jugs. How vexingly quick daft
zebras jump! The five boxing wizards jump quickly.

Machine learning models do not read text; they read integers. A tokenizer is the
bridge between the two. Byte-pair encoding starts from raw bytes and repeatedly
merges the most frequent adjacent pair, so that common sequences like "the",
" and", "ing", and " model" become single tokens while rare words still break
down into smaller known pieces.

def encode(text):
    ids = []
    for piece in pretokenize(text):
        ids.extend(bpe_merge(piece))
    return ids

for i in range(len(tokens)):
    print(tokens[i], counts[i])

The attention mechanism lets each position look at every other position. Query,
key, and value projections turn the input into three views; the scaled dot
product of queries and keys gives attention weights, and those weights mix the
values. Multiple heads do this in parallel, then the results are concatenated.

Fine-tuning adapts a pretrained model to a new task. Low-rank adaptation freezes
the original weights and trains a small low-rank update, so only a few percent of
the parameters move. This makes adaptation cheap enough to run on a single GPU,
which is why it became the default way to specialize open models.

She sells sea shells by the sea shore, and the shells she sells are surely sea
shells. Peter Piper picked a peck of pickled peppers. To be, or not to be, that
is the question: whether 'tis nobler in the mind to suffer.

café, naïve, résumé, Zürich, jalapeño, Москва, 東京, 001-234-5678, user@example.com,
https://example.com/path?query=value, {"key": "value", "count": 42}, [1, 2, 3].
""" * 3
