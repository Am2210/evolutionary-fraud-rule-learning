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

### Data preparation and feature engineering

- **Cleaned missing values:** converted special missing-value codes (-1) to NaN and created six binary missingness indicators.
- **Removed unnecessary predictors:** excluded the constant device fraud count and used month only for chronological splitting.
- **Created new features:** credit-limit tiers, email identity risk, credit-score-to-age ratio and current-to-previous address duration ratio.
- **Screened feature interactions:** identified combinations associated with higher fraud rates to seed evolutionary rule discovery.
- **Tested feature dependence:** removed suspected shortcut features in ablation experiments and compared model performance.

In the corrected pipeline, feature selection and category grouping are fitted on training data only. [Preprocessing code](src/data.py) · [Historical feature engineering and ablation](docs/HISTORICAL_EXPERIMENTS.md)

### Baseline model comparison

I compared four supervised machine learning models using a chronological split: **train on months 0–4, validate on months 5–6, and test on month 7**. The target was the binary fraud label; the models assigned risk scores to applications. This first model comparison is separate from the three-fold residual experiment below.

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

**Actual example 1 — standalone rule (historical experiment)**

```text
IF credit_limit_tier = very_high
AND has_other_cards = 0
THEN flag for review
```

In plain English: the proposed credit limit is above 1,500 in dataset units **and** the applicant has no other cards with the same bank.

| Month 7 test | Reviews | Fraud caught | Precision |
| --- | ---: | ---: | ---: |
| Evolved rule | 974 | 79 | 8.11% |
| EBM ranking | 974 | 155 | 15.91% |

The rule is readable, but EBM caught more fraud with the same workload. This is one historical example, not the entire experiment. The search used months 0–4 for training and months 5–6 for validation.

```mermaid
flowchart LR
    A["Candidate rules"] --> B["Evaluate performance"]
    B --> C["Select, combine and mutate"]
    C --> D["Improved candidates"]
    D --> B
```

I first tested whether evolved rules could replace machine learning models or improve their existing risk rankings. Standalone rules performed worse, and modifying model scores generally did not help. This led to the original **residual experiment**.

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

### How the original models were trained and tested

For the residual experiment, I refitted EBM in each of three chronological folds. Each fold had a training period, a validation month and a later test month.

| Historical fold | Train EBM | Validate / search residual rules | Test |
| --- | --- | --- | --- |
| 1 | Months 0–3 | Month 4 | Month 5 |
| 2 | Months 0–4 | Month 5 | Month 6 |
| 3 | Months 0–5 | Month 6 | Month 7 |

```mermaid
flowchart TD
    A["TRAIN: fit EBM using earlier applications and fraud labels"] --> B["VALIDATION: score applications with fitted EBM"]
    B --> C["Set score cutoff targeting top 0.5% for review"]
    C --> D["Keep the remaining validation applications"]
    D --> E["Search combinations of candidate rules using residual fraud labels"]
    C --> F["TEST: apply the same EBM and validation cutoff"]
    E --> G["Apply selected rules to the remaining test applications"]
    F --> G
    G --> H["Measure additional reviews and fraud caught"]
```

**Training:** EBM learned to predict fraud from historical labeled applications. **Validation:** I set a score threshold targeting 0.5% of applications for initial review. I then ran NSGA-II on the remaining validation applications, using their fraud labels to evaluate candidate rule sets. The historical objectives balanced penalized F1 (precision and recall) against additional alert volume. **Testing:** I transferred the validation cutoff to the next month and applied the residual rules to applications outside the initial EBM queue. Test labels measured how many frauds the queues captured.

Two important limitations remained: the candidate library reused rules from earlier experiments that had examined later months, and some historical rule screening or selection used test results. Therefore, the original chronological splits did not fully prevent leakage. Also, applying a fixed score cutoff to a new month could produce a different number of reviews than intended.

For example, the historical standalone search above used months 5–6 for validation; those months later served as test months in residual folds 1 and 2. Reusing that candidate library could bring future information into those folds. This is why the corrected experiment builds a new library for each fold instead.

[Historical methodology and experiment history](docs/HISTORICAL_EXPERIMENTS.md) · [Audit of temporal boundaries](docs/RESEARCH_AUDIT.md)

**Actual example 2 — historical residual rule set**

```text
IF (credit_limit_tier = very_high AND name_email_similarity <= 0.09516)
OR (credit_limit_tier = very_high AND date_of_birth_distinct_emails_4w <= 2)
THEN flag the remaining application for review
```

In plain English: the proposed credit limit is above 1,500, and either the name-to-email similarity is very low or at most two email addresses were observed among applicants sharing that date of birth in the preceding four weeks. Either branch is sufficient; an application matching both is counted once.

| Review queue | Applications reviewed | Fraud caught |
| --- | ---: | ---: |
| Initial EBM queue | 393 | 143 |
| Additional rule matches | 126 | 12 |
| Combined queue | 519 | 155 |

The additional queue had **9.52% precision** (12 of 126 reviews); the combined queue had 29.87% precision. This is a compact historical search candidate from fold 1: EBM trained on months 0–3 and the residual search used validation month 4. Its test-month result remains exploratory because of the historical candidate and selection limitations described above. It is **not** the archived headline policy responsible for the 116 cases below, and this example does not establish a matched-budget gain.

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

The original and redesigned residual experiments use the **same three chronological folds**. The correction is not a new train/test split: it changes what information the rule search can access, how rules are selected and how review capacity is enforced. In the original experiment, shared candidate rules could contain information from later months, some choices were influenced by test results, and score thresholds could produce variable workloads.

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

On test data, EBM selects the highest-risk 0.5% of applications first. For the additional review slots, we compare two options: keep going down the EBM ranking, or prioritize applications matching the evolved rules. If too many applications match, the higher EBM scores take priority. If too few match, EBM fills the remaining slots. The evolved policy filled all its slots with rule matches at both main budgets.

**Actual example 3 — corrected residual rule set (month 7 test, +0.50% additional capacity)**

```text
IF (device_distinct_emails_8w_clean = 0.0)
OR (employment_status = "CC")
OR (bank_branch_count_8w <= 1.0)
OR (proposed_credit_limit = 2000.0
    AND name_email_similarity <= 0.2156210810928569)
THEN prioritize the remaining application for review
```

Any one of these four branches qualifies an application:

- Zero distinct recorded email addresses on the banking website for that device in the previous eight weeks (missing values are handled separately).
- Employment category CC (an anonymized dataset code).
- At most one application recorded at the selected branch in the previous eight weeks.
- A proposed credit limit of exactly 2,000 in dataset units **and** low name-to-email similarity.

The rule library was built on months 0–5, selected using month 6, and frozen before evaluating month 7.

| Month 7 test | Total reviews | Total fraud | Additional fraud |
| --- | ---: | ---: | ---: |
| Initial EBM | 528 | 94 | — |
| EBM + evolved rules | 1,056 | 163 | 69 |
| Expanded EBM | 1,056 | 173 | 79 |

The 528 additional rule-prioritized reviews had **13.07% precision**. All 528 were rule matches. This example illustrates why readable reasons and additional fraud capture do not necessarily mean better overall performance at equal workload.

*The three examples are fitted rules from the synthetic research benchmark, not recommended production fraud rules. Exact conditions and historical example counts were checked against the local archived artifacts; the corrected example's counts are also in the [public fold-level results](results/corrected/fold_level_results.csv). See the [BAF feature definitions](https://raw.githubusercontent.com/feedzai/bank-account-fraud/main/documents/datasheet.pdf#page=2).*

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

The 95% paired bootstrap interval for that difference was **−39 to +8**. It includes zero, so the experiment does not establish superiority or statistical equivalence. EBM caught more fraud overall across all five tested review capacities when results from the three test months were added together. The evolved rules were competitive at the two main budgets.

![Paired confidence intervals for historical and corrected comparisons](figures/04_paired_uncertainty.png)

<details>
<summary>What do Replay Realized, Replay Fixed and Corrected Fixed mean?</summary>

- **Replay Realized:** reproduce the original rules and compare both approaches using the actual number of additional rule hits.
- **Replay Fixed:** reuse the original rules but enforce an exact additional review budget, retaining the original initial EBM queue.
- **Corrected Fixed:** develop new rules using the redesigned train/validation/test protocol and fix both initial and additional review counts.

At the +0.50% setting:

| Experiment | Extra reviews | Rules policy: extra fraud | EBM expansion: extra fraud |
| --- | ---: | ---: | ---: |
| Replay Realized | 1,521 | 116 | 246 |
| Replay Fixed | 1,945 | 211 | 306 |
| Corrected Fixed | 1,945 | 257 | 272 |

Compare policies within each experiment; initial queues and methodology differ between historical and corrected experiments.

</details>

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
