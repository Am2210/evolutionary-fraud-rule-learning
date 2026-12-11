# Evolutionary Fraud Rule Learning

**An Applied Research Study of Machine Learning, Genetic Algorithms and Capacity-Constrained Fraud Detection**

![Python 3.12](https://img.shields.io/badge/Python-3.12-326799)
![Explainable Boosting Machine](https://img.shields.io/badge/InterpretML-EBM-246C70)
![NSGA-II](https://img.shields.io/badge/Optimization-NSGA--II-334155)
![Temporal validation](https://img.shields.io/badge/Evaluation-Temporal%20backtest-526A85)
[![Research pipeline smoke test](https://github.com/Am2210/evolutionary-fraud-rule-learning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Am2210/evolutionary-fraud-rule-learning/actions/workflows/ci.yml)

**Can an interpretable set of fraud rules make better use of the same review team?** A review team can assess only so many applications. A second queue can catch more fraud simply by increasing the number of reviews. This study separates that volume effect from the value of changing **which** applications get reviewed.

On the historical held-out ranking, the rules caught **116** more fraud cases across **1,521** extra reviews. Giving those same slots to the original EBM ranking caught **246** more. After correcting the temporal pipeline, the rule policy came closer. Expanded EBM still led in pooled capture at all five tested budgets. The two primary paired intervals included zero, so the corrected results leave room for gains or losses on these months.

[Research journey](docs/RESEARCH_JOURNEY.md) · [Methodology](docs/METHODOLOGY.md) · [Matched results](results/corrected/matched_budget_results.csv) · [Reproduce the smoke run](docs/REPRODUCIBILITY.md)

## The benchmark

BAF Variant IV contains **1,000,000 synthetic bank-account-opening applications**, **11,030 labeled fraud cases (1.103%)**, 30 predictor fields, and eight indexed months. The original benchmark is intended for machine learning and fairness research under imbalance and distribution shift. Monthly fraud prevalence in this file ranged from **0.733% to 1.568%**. The pipeline excludes month from the predictors and uses it to split the data. [Benchmark paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html) · [Dataset setup and terms](data/README.md) · [Monthly profile](results/historical/monthly_target_profile.csv)

## How the research evolved

```mermaid
flowchart LR
    A["Data quality, drift<br/>and interaction screening"] --> B["Conventional models<br/>and baseline ablation"]
    B --> C["Single-rule GA<br/>F0.5 and F1"]
    C --> D["NSGA-II rule sets<br/>and score hybrids"]
    D --> E["Residual rules<br/>behind EBM"]
    E --> F["Bootstrap, ablation,<br/>seeds and coevolution"]
    F --> G["Frozen historical<br/>matched-capacity replay"]
    G --> H["Fold-local search,<br/>capacity and fairness"]
```

The original experiments moved from standalone rule discovery to override and score-boost hybrids, then to a second review tier. Single rules lost to all three ranked comparators across **41 matched-count evaluations per model**. Mean EBM override capture fell at all four budgets. Score boosting fell at the first three and was effectively flat at the fourth. Cooperative coevolution generally lost to the simpler residual search at the operational caps. [Historical experiments](docs/HISTORICAL_EXPERIMENTS.md) · [Experiment registry](docs/EXPERIMENT_REGISTRY.csv)

### Conventional benchmarks

These are the **historical** corrected-feature, out-of-time month-7 results (105,580 applications and 984 fraud cases). “PR-AUC” in the historical outputs is scikit-learn average precision. EBM led on both metrics in this comparison.

- **EBM:** 0.1032 average precision and 0.8604 ROC-AUC.
- **XGBoost:** 0.0956 and 0.8497.
- **Logistic regression:** 0.0843 and 0.8454.
- **Depth-5 decision tree:** 0.0332 and 0.7704.

[Benchmark figure](figures/01_baseline_benchmarks.png) · [Source values](results/historical/baseline_benchmarks.csv)

## Corrected evaluation design

```mermaid
flowchart LR
    A["Train months"] --> B["Fit preprocessing and EBM"]
    A --> C["Build fold-specific rule library"]
    C --> D["Validation residuals<br/>select policy"]
    B --> D
    B --> E["Frozen test EBM scores"]
    D --> F["Frozen typed rules"]
    E --> G["Preserve first-tier queue"]
    F --> H["Rank residual rule hits"]
    G --> H
    G --> I["Expand original EBM ranking"]
    H --> J["Identical total reviews"]
    I --> J
    J --> K["Reveal labels and compare capture"]
```

```mermaid
flowchart LR
    F1["Fold 1: train 0–3"] --> V1["Validate 4"] --> T1["Test 5"]
    F2["Fold 2: train 0–4"] --> V2["Validate 5"] --> T2["Test 6"]
    F3["Fold 3: train 0–5"] --> V3["Validate 6"] --> T3["Test 7"]
```

Each rule is an **AND** of typed predicates, and a rule set joins those rules with **OR**. For example, a toy policy might use `(signal_a > x AND flag_b = true) OR (category_c = y)`. Training data supplies thresholds and supervised interaction candidates. NSGA-II searches rule-index sets using two validation objectives: maximize additional fraud capture at fixed review capacity and minimize predicate count. Non-dominated sorting and crowding preserve alternatives across those objectives. Validation capture, then rule simplicity and stable ordering, determine the frozen policy.

Within a fold, every expanded policy preserves the same first-tier EBM queue. Rules prioritize eligible hits, with EBM score ordering and a stable row-key tie-break. Overflow is truncated, and unfilled slots fall back to the next EBM-ranked applications. Comparators include expanded EBM, random residual sampling, a single rule, greedy rules, and a residual logistic classifier. [Methodology and selection protocol](docs/METHODOLOGY.md)

## What changed at the same review count

![Matched review-budget frontier for historical replay and corrected temporal evaluation](figures/02_matched_budget_frontier.png)

**Historical replay.** The S22 cutoff procedure and saved rules were replayed with a refitted historical EBM. At the headline realized volume, the rules added **116** cases and score-ranked expansion added **246**. The paired difference was **−130** cases (95% interval **−166 to −95**). This reproduces the historical volume finding and measures the opportunity cost of assigning those same slots to the rules. The replay retains the original candidate selection limitations. [Historical counts and review totals](results/historical/matched_budget_results.csv) · [Protocol comparison figure](figures/03_historical_vs_corrected.png)

**Corrected temporal evaluation.** The primary tier used 0.50% of applications in each test fold. Added fraud capture and paired differences below are pooled across test months 5–7.

- **+0.25% capacity, 2,918 total reviews:** evolved rules added **130** cases and expanded EBM added **135**. The difference was **−5** (95% paired interval **−25 to +15**).
- **+0.50% capacity, 3,890 total reviews:** evolved rules added **257** and expanded EBM added **272**. The difference was **−15** (95% paired interval **−39 to +8**). The evolved policy was competitive with the tested residual strategies. The single-rule policy also added **257**, the greedy policy **254**, and the residual logistic classifier **233**.
- At +0.50%, the evolved rules uniquely captured **62** fraud cases and expanded EBM uniquely captured **77**. All second-tier evolutionary alerts at both primary budgets were rule hits. EBM score ordering still prioritized those hits.

![Fraud cases captured only by the evolved rules or only by expanded EBM at the two corrected review budgets](figures/05_complementary_coverage.png)

[Fold-level results](results/corrected/fold_level_results.csv) · [Rule complexity](figures/06_rule_complexity.png)

## Statistical and operational interpretation

Intervals come from paired application resampling within each test month, conditional on fitted models and frozen policies. A corrected interval spanning zero leaves the direction uncertain. These experiments did not define an equivalence margin. The three evaluation months had already informed the research.

![Paired bootstrap intervals for the fraud capture difference between evolved rules and expanded EBM in the historical replay and corrected evaluation](figures/04_paired_uncertainty.png)

At +0.50%, evolved rules required **7.57** additional reviews per additional fraud case versus **7.15** for expanded EBM. Under the paper’s encoded age boundary, the evolved policy reviewed **3.12%** of applications in the >50 group and **0.70%** in the ≤50 group. Changes in group error gaps relative to expanded EBM differed by budget and boundary. The synthetic benchmark and subgroup metrics support a retrospective analysis of alert burden. Real-world suitability would require independent data, operational cost evidence and governance review. [Statistical analysis](docs/STATISTICAL_ANALYSIS.md) · [Fairness and operations](docs/FAIRNESS_AND_OPERATIONS.md) · [Fairness and workload figure](figures/07_fairness_and_workload.png)

## Reproduce the portfolio

Python 3.12 is the runtime. The included fixture uses synthetic data unrelated to BAF. Run it locally or through the included GitHub Actions workflow.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B -m src.run --config configs/smoke.json --output-dir runs/smoke
python -B -m src.verify --root runs/smoke
```

After acquiring and checksum-verifying the benchmark, run the corrected pipeline with `configs/corrected.json`. Generate portfolio figures from the versioned aggregate CSVs with `python -B -m src.figures`. The historical replay additionally requires frozen private inputs, so this release preserves its aggregate evidence and describes its dependencies. [Reproduction guide](docs/REPRODUCIBILITY.md)

- [Source](src/) contains the executable pipeline, typed rules, NSGA-II search, capacity policies, paired evaluation and plotting.
- [Configurations](configs/) and [tests](tests/) specify the fold boundaries, budgets, seeds and smoke checks.
- [Historical evidence](results/historical/) contains archived baseline and exploratory comparisons plus the exact-capacity replay.
- [Corrected evidence](results/corrected/) contains the fold-local evaluation, comparator results and subgroup analysis.
- [Audit](docs/RESEARCH_AUDIT.md) and [limitations](docs/LIMITATIONS.md) document leakage repairs, negative findings, remaining threats to validity and a future locked test on BAF Variant V.

## Citations and acknowledgments

This portfolio documents the public-benchmark extension of graduate capstone research at the University of Illinois Chicago. It acknowledges the collaborators and faculty who contributed to the original research. The portfolio preserves the historical results through aggregate evidence and original documentation. Cite this portfolio through [CITATION.cff](CITATION.cff). The dataset has its own distribution terms, documented in [data/README.md](data/README.md).

- Jesus et al. (2022), *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html)
- Deb et al. (2002), *A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II*. [IEEE paper](https://doi.org/10.1109/4235.996017)
- InterpretML, *Explainable Boosting Machine*. [Algorithm documentation](https://interpret.ml/docs/ebm.html)
