# Cleave -- byte-level BPE tokenizer from scratch. Pure stdlib, no dependencies.
PY ?= python3

.PHONY: demo html test clean
demo:
	$(PY) -m cleave.demo

html:
	$(PY) -m cleave.export_html

test:
	$(PY) tests/test_cleave.py

clean:
	rm -f cleave_tokenizer.html
	find . -name __pycache__ -type d -exec rm -rf {} +
