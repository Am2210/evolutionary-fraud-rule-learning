# Reproducibility

## Quick check without benchmark data

From the repository root, create an isolated Python 3.12 environment and install the packages pinned in [requirements.txt](../requirements.txt).

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B -m src.run --config configs/smoke.json --output-dir runs/smoke
python -B -m src.verify --root runs/smoke
```

The [smoke configuration](../configs/smoke.json) uses the small checked-in synthetic fixture, independent of the BAF release. The workflow in [.github/workflows](../.github/workflows/) runs this check without downloading BAF or fitting the full temporal experiment.

## Corrected BAF experiment

Follow [dataset acquisition](../data/README.md). Place the byte-identical Variant IV CSV at `data/Variant IV.csv`. The benchmark configuration checks the expected SHA-256, schema and temporal boundaries before scoring.

```bash
python -B -m src.run --config configs/corrected.json --output-dir runs/corrected
python -B -m src.verify --root runs/corrected
```

The corrected configuration reads the benchmark CSV and creates a fold-specific library from earlier months. All benchmark predictions, masks and selected predicates stay under the ignored run directory. Temporary and regenerated outputs can be discarded independently of [versioned results](../results/README.md). Full training is substantially more expensive than the smoke run. The archived Phase 2 corrected EBM fits for three folds took roughly 6.4 minutes in total on the original machine, excluding scoring and evaluation. Hardware, threading and the numerical environment can affect runtime and scores.

## Versioned results and figure regeneration

```bash
python -B -m src.figures
```

The plotter reads aggregate CSV inputs under `results/` and writes the portfolio figures under `figures/`. This regeneration requires no dataset, original D-drive path, private row files or historical model fitting. The archived aggregates document a completed run. A fresh rerun writes to its own output directory. Compare that rerun to the archive before updating tracked evidence, and retain the underlying config and verification record for any update.

The [archive provenance](../results/archive_provenance.json) records the benchmark hash, dependencies, folds, search parameters, bootstrap settings, seeds and verification counts that produced the phase-two aggregates. Historical conventional baseline figures are from the earlier OOT corrected-feature stage, with a separate cohort and model fit. Compare policies within the same evidence lane.

## Historical replay dependencies

Historical aggregate evidence is supplied under [results/historical](../results/historical/). A full reproduction of the historical replay requires the original aligned corrected Stage 08 baseline and rule feature tables, the archived Stage 22 fold/budget rules, the original validation-threshold code path and matching environment. The replay refitted the Stage 19/22-style EBM and recovered the saved counts. Older results, rounded rule representations and the original candidate selection have the limits documented in [historical experiments](HISTORICAL_EXPERIMENTS.md).

The historical feature tables, rule strings, scores, individual labels and alert masks are private inputs and are omitted from distribution. The corrected runner and figure commands have no dependency on them.
