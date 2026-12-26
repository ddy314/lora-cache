PYTHON ?= python3
export PYTHONPATH := .
export OMP_NUM_THREADS := 2
export MKL_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export SOURCE_DATE_EPOCH := 1798243200
export FORCE_SOURCE_DATE := 1
export TZ := UTC
export MPLBACKEND := Agg
export USE_TF := 0
export USE_FLAX := 0
export TOKENIZERS_PARALLELISM := false
LATEX = TEXINPUTS=./iclr: latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=.build

.PHONY: help demo checksums verify test analysis explorer figures tables paper preview reproduce package

help:
	@printf '%s\n' 'make demo          run a NumPy-only handoff and the width example' \
	    'make checksums     compare the local files with the packaged release' \
	    'make verify        validate all compact records without a GPU or model' \
	    'make test          run tests, including PEFT if installed' \
	    'make analysis      rebuild summaries and paired intervals' \
	    'make paper         compile the preprint from the supplied assets' \
	    'make preview       compile the same text with the ICLR preview style' \
	    'make reproduce     check the evidence and rebuild summaries, figures and both PDFs'

demo:
	$(PYTHON) scripts/demo.py

checksums:
	sha256sum --strict -c --quiet SHA256SUMS

verify:
	$(PYTHON) scripts/verify.py
	$(PYTHON) scripts/replications.py
	$(PYTHON) scripts/seeds.py

test:
	$(PYTHON) -m pytest -q tests

analysis:
	$(PYTHON) scripts/analyze.py

explorer:
	$(PYTHON) scripts/explorer.py

figures:
	$(PYTHON) scripts/figures.py

tables:
	$(PYTHON) scripts/tables.py

paper:
	mkdir -p artifacts paper/.build
	cd paper && $(LATEX) paper.tex
	$(PYTHON) scripts/check_tex.py paper
	cp paper/.build/paper.pdf artifacts/one-kv-cache.pdf

preview:
	mkdir -p artifacts paper/.build
	cd paper && $(LATEX) iclr-preview.tex
	$(PYTHON) scripts/check_tex.py iclr-preview
	cp paper/.build/iclr-preview.pdf artifacts/iclr-preview.pdf

reproduce:
	$(MAKE) verify
	$(MAKE) test
	$(MAKE) analysis
	$(MAKE) tables
	$(MAKE) explorer
	$(MAKE) figures
	$(MAKE) paper
	$(MAKE) preview

package:
	$(PYTHON) scripts/package.py
