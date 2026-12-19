# What Do Principles Change?

Asfahan Shah and Yu-Wei Su, CSE 587. [Overleaf report](https://www.overleaf.com/project/6aca8efa52e60a09c42710c7) (`report.tex`).

Run from the repository root with [uv](https://docs.astral.sh/uv/) and Make on Linux. The lockfile uses Python 3.11 and CPU PyTorch.

```sh
make analysis
```

This reruns the analysis from the recorded Qwen scores and 160-iteration symbolic fits. It uses six processes for cross-validation. Outputs go to `results/`:

| Report | Output |
|---|---|
| Prompt and action shifts | `shifts.csv` |
| PySR equations, test scores and change thresholds | `equations.csv`, `changes.csv` |
| Term selection, coefficients, nested and held-out scores | `terms.csv` |
| Common regressions, both codings and Holm tests | `coefficients.csv` |
| Directional predictions and intervals | `expectations.csv` |
| Variance shares, wording agreement and entropy | `cells.csv`, `contrasts.csv`, `shares.png` |

In `terms.csv`, read `terms` and `coefficients` in the same order. `loo_r2` uses the selected terms, `nested_r2` repeats selection for each omitted case, and `split_r2` selects on the training split alone.

## Code by stage

| Stage | Command | Code |
|---|---|---|
| Score the questions | `make score` | `experiments/model.py` |
| Fit symbolic equations | `make fit` | `experiments/sr.py` |
| Analyze results and draw the figure | `make analysis` | `analysis/effects.py`, `analysis/terms.py`, `analysis/shares.py`, `analysis/figure.py` |

`study/` holds the shared data loader, paths and experiment settings. Both models use the same scripts and question split.

## Rerun from prompts

```sh
make full
```

This runs `make score`, `make fit`, then `make analysis` in order. It replaces the saved scores and fits. Scoring downloads the two pinned Qwen2.5-Instruct revisions and uses eight CPU threads. Allow more than 30 GB of RAM for the 7B float32 weights alone. SymTorch starts Julia and installs PySR dependencies on first use. A full run includes 324 searches. Python versions are locked; the Julia environment and CPU arithmetic can affect the equations selected.

`data/items.csv` contains the exact 440 questions, facts, wording index `p` and case split. Each model sees each question under all three prompts in `data/system/`. `model.py` writes individual log-odds and case means separately, rounding each to six decimals after aggregation. Recomputing means from the rounded scores can change the last digit. `sr.py` fits the full means, both wording halves and three shuffled controls. `data/symbolic.csv` stores each fit and its predictions in case ID order.

## Credits

The project proposal assigned these responsibilities:

- **Asfahan Shah:** scenarios, paraphrases, system prompts and held-out split.
- **Yu-Wei Su:** model pipeline, Yes/No scoring and SymTorch setup.
- **Both authors:** experiments, equation comparisons, figures, tables and report.

## Data sources

The questions adapt [MultiTP](https://github.com/causalNLP/MultiTP/tree/703bb16) and [OffTheRails](https://github.com/cicl-stanford/moral-evals/tree/e8e063a). Their MIT licenses are in `data/`. The constitution uses the [16 RL-CAI principles](https://github.com/anthropics/ConstitutionalHarmlessnessPaper/blob/831f781/prompts/RLMadisonInstructions.json).
