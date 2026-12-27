# What cleave doesn't do

- **Simplified pre-tokenization.** GPT-2's split pattern needs the
  third-party `regex` module. Cleave uses an approximation built on the
  standard `re`. It never affects the round-trip, since the pieces always
  join back to the input, but its word and space boundaries can differ from
  GPT-2's.
- **Slow training.** Each merge recounts every pair in the corpus. On my
  laptop, 256 merges take 0.5 s on 21 KB and 2.5 s on 103 KB, and the time
  grows with corpus size times the number of merges. A multi-megabyte corpus
  takes minutes. Production tokenizers update the counts incrementally.
- **Only its own vocabularies.** It can't load GPT-2's, tiktoken's or Hugging
  Face's, so its token counts aren't the ones an API would bill you for.
- **No normalization.** The one-code-point and two-code-point spellings of
  `é` encode differently. That's what keeps the round-trip exact; normalize
  before encoding if you want them treated alike.
- **The browser page uses the browser's Unicode tables.** Its encoder matches
  Python's on the tested inputs, but a browser with a newer Unicode version
  knows letters Python doesn't. Node 24 (Unicode 17.0) treats 9,039 code
  points as letters or numbers that Python 3.13 (Unicode 15.1) doesn't, and
  text that uses them can split differently.
- **Cost figures are illustrative.** `cost_estimate` multiplies the token
  count by reference rates to show scale. They aren't live prices.
