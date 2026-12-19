export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export JULIA_NUM_THREADS = 1
RUN = nice uv run --locked python -m

.PHONY: analysis full score fit
analysis:
	$(RUN) analysis.effects
	$(RUN) analysis.shares
	$(RUN) analysis.figure
	$(RUN) analysis.terms

score:
	$(RUN) experiments.model

fit:
	$(RUN) experiments.sr

full:
	$(MAKE) score
	$(MAKE) fit
	$(MAKE) analysis
