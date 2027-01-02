# What the tests check

The tests are in `tests/test_cleave.py`, apart from the comparison with tiktoken.

| Claim | Test |
| ----- | ---- |
| `decode(encode(text)) == text` for any valid Unicode text, including 500 seeded strings of random code points, half of them drawn from all 17 planes | `test_roundtrip_is_lossless`, `test_roundtrip_on_random_bytes_as_text`, `test_roundtrip_on_random_code_points`, `test_encode_decode_identity_stress` |
| That includes zero-width characters, lookalike letters, emoji sequences, combining marks and mixed scripts | `test_roundtrip_zero_width_characters`, `test_roundtrip_lookalike_letters`, `test_roundtrip_emoji`, `test_roundtrip_combining_marks`, `test_roundtrip_mixed_scripts` |
| A lone surrogate, which isn't valid Unicode, raises `UnicodeEncodeError` instead of being guessed at, in text and in a special token | `test_lone_surrogate_is_rejected` |
| The exported page's JavaScript encoder gives the same ids as the Python one on the tested texts. With the letters under [limits.md](limits.md) it can differ | `test_exported_js_encoder_matches_python` (runs the page's code under node) |
| The most frequent pair is merged first, and training is deterministic | `test_known_merge_happens`, `test_training_is_deterministic` |
| More merges never give more tokens (the smaller vocab's merges are a prefix of the larger one's, checked along with 300 seeded probes), and a sentence like the training text comes to over 1.5 bytes per token with a 500-token vocabulary | `test_more_merges_means_fewer_tokens`, `test_bpe_actually_compresses` |
| A special token is always one id, and text containing special tokens round-trips | `test_special_tokens_not_split`, `test_special_tokens_roundtrip`, `test_overlapping_specials_prefer_longest`, `test_special_token_listed_twice_has_one_id` |
| Training learns nothing from the text of a special token | `test_training_leaves_special_tokens_out` |
| Training a tokenizer again starts over, and it still round-trips | `test_training_again_starts_over` |
| A saved and reloaded tokenizer gives identical ids, whatever its special tokens are | `test_save_load_roundtrip`, `test_save_load_no_merges_restores_state`, `test_save_load_random_tokenizers` |
| Decoding an id the tokenizer never made raises a `ValueError` that names it | `test_decode_out_of_range_id_raises_valueerror` |
| The invisible-character corpus has the right names, covers its full ranges, and every character in it round-trips | `test_invisible_corpus_is_well_formed` |
| The corpus matches its JSON Schema, and the schema refuses broken entries | `test_invisible_corpus_matches_its_schema` (needs `jsonschema`) |
| A changed, missing or added JSON file in `data/` no longer matches `data/SHA256SUMS` | `test_checksums_catch_any_change_to_the_data` |
| With GPT-2's published merges, `GPT2Tokenizer` gives the ids OpenAI's tiktoken gives, on every valid code point, 200,000 random strings and this repository's files, except next to letters newer than Python's copy of Unicode ([docs/gpt2.md](gpt2.md)) | `tests/gpt2_against_tiktoken.py`, which CI runs, and four tests that need no download, such as `test_gpt2_ids_are_the_published_ones` |
| The token counts in the inflation table in docs/invisible-characters.md are what the tokenizer gives, and every variant in it round-trips | `test_invisible_character_inflation_table` |

There are no runtime dependencies: `dependencies = []` in `pyproject.toml`. The
test job installs only pytest, coverage and jsonschema, and the comparison with
GPT-2 installs tiktoken.


