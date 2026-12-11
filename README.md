# Evolutionary Fraud Rule Learning

**Can genetic algorithms help a bank detect more fraud without increasing its investigation workload?**

![Python 3.12](https://img.shields.io/badge/Python-3.12-326799)
![InterpretML](https://img.shields.io/badge/InterpretML-EBM-246C70)
![NSGA-II](https://img.shields.io/badge/Optimization-NSGA--II-334155)
[![Research pipeline smoke test](https://github.com/Am2210/evolutionary-fraud-rule-learning/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Am2210/evolutionary-fraud-rule-learning/actions/workflows/ci.yml)

This research grew out of a TransUnion-sponsored graduate capstone at the University of Illinois Chicago. I extended the investigation to a public fraud dataset, compared machine learning with automatically generated business rules, and revisited the original findings using a fairer evaluation.

**The short story:** Rules recovered fraud missed by a machine learning model, but simply reviewing more cases using that model worked better. A redesigned rule policy narrowed the gap and identified some different fraud cases. The study did not establish that rules outperform the model.

[Data and model](#1-data-and-baseline-model) · [Original experiment](#2-original-experiment--detecting-missed-fraud) · [Fair comparison](#3-why-the-original-result-needed-a-fair-comparison) · [What changed](#4-what-i-corrected) · [Final results](#5-final-results) · [Business takeaway](#6-business-takeaway)

## 1. Data and baseline model

A bank cannot investigate every application. A fraud model assigns a risk score to each application so investigators can review the highest-risk cases first.

| Dataset: Bank Account Fraud (BAF), Variant IV | |
| --- | ---: |
| Synthetic bank-account applications | 1,000,000 |
| Fraudulent applications | 11,030 (1.103%) |
| Predictor fields | 30 |
| Time periods | 8 months |

I explored missing-value codes, feature relationships and changes in fraud prevalence over time. I compared four machine learning models using a chronological test period.

| Model | Average precision | ROC-AUC |
| --- | ---: | ---: |
| **Explainable Boosting Machine (EBM)** | **0.1032** | **0.8604** |
| XGBoost | 0.0956 | 0.8497 |
| Logistic regression | 0.0843 | 0.8454 |
| Decision tree | 0.0332 | 0.7704 |

**Why EBM?** It performed best in this historical month-7 comparison and provides an interpretable scoring model. It became the primary model for the residual experiments.

[Dataset and terms](data/README.md) · [Benchmark results](results/historical/baseline_benchmarks.csv) · [Model comparison figure](figures/01_baseline_benchmarks.png)

## 2. Original experiment — detecting missed fraud

### What is an evolutionary fraud rule?

A rule is a readable condition that flags an application for investigation. A genetic algorithm searches for useful combinations of conditions instead of requiring a person to write every rule manually.

```text
IF (signal_A > threshold AND signal_B = category)
OR (signal_C > threshold)
THEN flag for review
```

*Illustrative rule using fictional features, not a fitted rule from the dataset.*

```mermaid
flowchart LR
    A["Candidate rules"] --> B["Evaluate performance"]
    B --> C["Select, combine and mutate"]
    C --> D["Improved candidates"]
    D --> B
```

I explored standalone rules, rule sets and rules that modified model scores. Standalone rules lost to conventional model rankings in 41 matched-count comparisons per comparator; the score hybrids generally did not help. This led to the original **residual experiment**.

### How the original residual approach worked

Instead of replacing EBM, I kept its initial review queue. I searched for rules that could identify fraud among the remaining applications — the **residual population**, meaning every application not selected for the first review queue, not just known fraud cases.

```mermaid
flowchart TD
    A["All applications"] --> B["EBM assigns fraud risk scores"]
    B --> C["High-risk applications: initial review queue"]
    B --> D["Remaining applications: residual population"]
    D --> E["Evolutionary rules flag additional cases"]
    C --> F["Combined investigation queue"]
    E --> F
```

The original EBM score threshold was chosen on validation data to target a 0.5% initial review rate and transferred to the test month. Evolutionary search targeted residual fraud on validation data, using a penalized F1 objective and an alert-rate objective. Matching residual cases formed an additional queue. Actual review volumes could differ from the nominal targets.

**Original finding:** At the nominal +0.50% additional budget, the rules recovered **116 additional fraud cases across 1,521 extra reviews** over three test months. That is about 39 extra cases per month on average.

This was promising as an added-volume result. It did **not** yet show that the rules made better use of the investigation team's capacity.

[Original experiments](docs/HISTORICAL_EXPERIMENTS.md) · [Historical results](results/historical/replay_reconciliation.csv)

## 3. Why the original result needed a fair comparison

The original question was: **Can rules catch fraud that EBM has not flagged?**

The follow-up question was: **Would the bank catch more fraud by spending those same extra review slots on EBM instead?**

Imagine 100 review slots. The first 50 stay with EBM. There are two ways to allocate the remaining 50:

```mermaid
flowchart TD
    A["Same first 50 EBM reviews"] --> B["Option A: next 50 highest EBM scores"]
    A --> C["Option B: 50 residual rule-prioritized cases"]
    B --> D["100 total reviews"]
    C --> E["100 total reviews"]
```

*Illustration of equal review capacity, not actual dataset counts.*

I replayed the historical experiment and compared the original rules against the **same fitted EBM ranking**, using exactly the same additional review count.

| Historical replay | Initial EBM | EBM + rules | EBM expanded |
| --- | ---: | ---: | ---: |
| Total reviews | 1,855 | 3,376 | 3,376 |
| Additional reviews | — | 1,521 | 1,521 |
| Additional fraud caught | — | **116** | **246** |

**What this revealed:** Expanding EBM caught 130 more fraud cases than the historical rules for the same workload. The original result was real, but additional detection alone was not evidence of better allocation.

[Historical matched-capacity results](results/historical/matched_budget_results.csv)

## 4. What I corrected

The original research already used chronological splits, but some candidate rules had been developed with information from later months and some choices were influenced by test results. The original score thresholds also did not enforce an exact review count.

| Original approach | Redesigned approach |
| --- | --- |
| Shared rule candidates could use information from later periods. | Build a separate rule library using only each fold's training data. |
| Some candidate screening or selection used test results. | Select rules on validation data and freeze them before testing. |
| Score thresholds targeted review rates; actual workload could vary. | Give competing policies exactly the same review count. |
| Search optimized residual F1, penalties and alert rate. | Maximize fraud capture at fixed capacity while minimizing rule complexity. |

### Train, validate, then test

```mermaid
flowchart LR
    A["Train: build EBM and candidate rules"] --> B["Validate: choose rule policy"]
    B --> C["Freeze model and rules"]
    C --> D["Test on the next month"]
```

| Fold | Train | Validate | Test |
| --- | --- | --- | --- |
| 1 | Months 0–3 | Month 4 | Month 5 |
| 2 | Months 0–4 | Month 5 | Month 6 |
| 3 | Months 0–5 | Month 6 | Month 7 |

The redesigned search uses NSGA-II, a multi-objective genetic algorithm. It searches for rule sets that catch more fraud on validation data while keeping the number of conditions small.

On test data, the first 0.5% of applications are selected by EBM risk score. The second tier is filled either by continuing down the same EBM ranking or by prioritizing rule matches in the residual population. EBM scores order the rule matches, and EBM fills any unused slots. No fallback was needed for the evolved policy at the two main budgets.

[Detailed methodology](docs/METHODOLOGY.md) · [Research audit](docs/RESEARCH_AUDIT.md)

## 5. Final results

The corrected experiment compared both approaches on the same three test months, with the same initial queue and identical additional review capacity.

| Additional review capacity | Extra reviews | EBM expanded: additional fraud | EBM + evolved rules: additional fraud |
| --- | ---: | ---: | ---: |
| +0.25% | 973 | **135** | 130 |
| +0.50% | 1,945 | **272** | 257 |

At the larger budget, the evolutionary policy caught about **95% as many additional fraud cases** as expanded EBM. The historical and corrected experiments used different protocols, so this is not a controlled estimate of the effect of any one correction.

### Did the rules catch different fraud?

```mermaid
flowchart TD
    A["Additional fraud caught at +0.50% capacity"] --> B["EBM only: 77"]
    A --> C["Both approaches: 195"]
    A --> D["Evolved rule policy only: 62"]
```

Although the rule policy missed 77 cases captured by EBM expansion, it found 62 other cases. The net difference was −15 cases.

The 95% paired bootstrap interval for that difference was **−39 to +8**. It includes zero, so the experiment does not establish superiority or statistical equivalence. Expanded EBM had the higher pooled capture at all five tested budgets.

![Paired confidence intervals for historical and corrected comparisons](figures/04_paired_uncertainty.png)

[Full results](results/corrected/matched_budget_results.csv) · [Coverage figure](figures/05_complementary_coverage.png) · [Statistical analysis](docs/STATISTICAL_ANALYSIS.md)

## 6. Business takeaway

**For a bank focused on catching the most fraud at a fixed review capacity, expanding EBM is the better starting point on the available evidence.** Rules may still be useful for identifying complementary cases and providing readable reasons for review, but those benefits need further validation.

The research also found that a single-rule policy matched the larger evolved rule set at the +0.50% budget, illustrating why added complexity needs to justify its cost. Subgroup analysis showed mixed changes in age-group error rates and review burden.

The main lesson is to compare models against the business decision they support, not simply whether they detect additional cases.

**Limitations:** The dataset is synthetic, the three test months were previously explored, and the uncertainty estimates condition on the fitted policies and observed months. Independent data, fraud severity, investigator costs and governance would need to be assessed before deployment.

[Fairness and operations](docs/FAIRNESS_AND_OPERATIONS.md) · [Limitations](docs/LIMITATIONS.md)

## 7. Technical details and reproducibility

The full research journey, including standalone genetic algorithms, OR-of-AND rules, score hybrids, cooperative coevolution, ablation, seed stability and complexity experiments, remains documented separately.

| Explore further | Contents |
| --- | --- |
| [Research journey](docs/RESEARCH_JOURNEY.md) | How the experiments developed |
| [Experiment registry](docs/EXPERIMENT_REGISTRY.csv) | 49 entries, including unsuccessful and incomplete experiments |
| [Methodology](docs/METHODOLOGY.md) | EBM, typed rules, NSGA-II and evaluation design |
| [Historical evidence](results/historical/) | Original experiments and matched replay |
| [Corrected evidence](results/corrected/) | Matched comparisons, subgroup and fold-level results |
| [Source code](src/) and [tests](tests/) | Modular Python pipeline and automated verification |
| [Reproducibility guide](docs/REPRODUCIBILITY.md) | Setup, benchmark execution and figure regeneration |

<details>
<summary>Run the synthetic smoke test (Python 3.12)</summary>

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B -m src.run --config configs/smoke.json --output-dir runs/smoke
python -B -m src.verify --root runs/smoke
```

GitHub Actions runs the synthetic fixture without downloading the benchmark. For full corrected evaluation, acquire the benchmark through its official distribution and follow the reproducibility guide. Historical replay requires private archived inputs and is supplied here as aggregate evidence.

</details>

## Citations and acknowledgments

This portfolio documents the public-benchmark extension of collaborative graduate capstone research at UIC. I acknowledge the collaborators and faculty who contributed to the original research. This portfolio artifact is distinct from the original collaborative manuscript.

- Jesus et al. (2022), [Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html).
- Deb et al. (2002), [A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II](https://doi.org/10.1109/4235.996017).
- InterpretML, [Explainable Boosting Machine](https://interpret.ml/docs/ebm.html).

[Cite this portfolio](CITATION.cff) · [Dataset distribution terms](data/README.md)
