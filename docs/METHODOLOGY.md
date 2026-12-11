# Methodology

## What the evaluation holds constant

Fraud review is a ranking and allocation problem. The primary model scores each application. The corrected evaluation fixes the number of initial reviews at 0.5% of each test cohort and measures how alternative policies fill a second tier. The main extra capacities are +0.25% and +0.50% of all applications. The frontier adds +0.10%, +0.75% and +1.00% operating points. Comparisons use identical rows, identical primary scores, the same initial reviews and the same extra review count within each fold and operating point.

## Temporal validation

The evaluation uses the benchmark's integer month field to define three expanding windows.

- **Fold 1** trains on months 0–3, validates on month 4 and tests on month 5.
- **Fold 2** trains on months 0–4, validates on month 5 and tests on month 6.
- **Fold 3** trains on months 0–5, validates on month 6 and tests on month 7.

The test months are disjoint. The training windows overlap, and months that serve as an early test block become available to later windows through chronology. The pipeline constructs features and candidates from each training block and selects solely on the corresponding validation block. It withholds the test label from policy construction and records the frozen policy before evaluation.

## Features and eligible candidates

Feature semantics include explicit missingness flags and masking selected sentinel values. Fixed transformations derive features such as credit-limit bands, email identity risk and stability or risk ratios. Learned column inclusion and category support use the training block. Unseen and insufficiently supported categories have a common bucket. Neither month nor the outcome is a feature.

The rule library screens supported numeric thresholds, category conditions and cross-feature pairs on training data. Smoothed fraud lift ranks eligible candidates. The evaluated pipeline lists up to 96 conjunctions per fold, with at most two predicates in each conjunction. A predicate contains a feature, comparison operator and typed value. A conjunction fires when all its predicates pass. The policy fires when any selected conjunction passes. This OR-of-AND structure lets each alert cite a human-readable reason and supports inference over boolean masks. Missing-value behavior is explicit. A synthetic illustration of the structure is `(demo_signal > 2 AND demo_flag = true) OR (demo_group = "b")`. These placeholders are unrelated to the BAF rule sets.

## Validation objectives and search

The genetic algorithm encodes a candidate as a small set of distinct indices into the fold-specific rule library. It maximizes extra true positives at exact capacity and minimizes predicate count. It uses non-dominated sorting to group trade-offs, crowding distance within a front, tournament selection, crossover and add, drop or replace mutation. Elitist survival retains candidates from parents and offspring according to rank and crowding. The evaluated corrected search uses population 32, 16 generations and a maximum capacity of four conjunctions. Validation ranks the feasible policies by capture, then fewer predicates, fewer rules and stable genome ordering. The one-rule comparator scans the library exhaustively. A preconfigured two-rule limit and greedy addition expose the trade-off with search and policy size. [NSGA-II paper](https://doi.org/10.1109/4235.996017)

Historical F-scores are a separate objective. $F_{0.5}$ weights precision more heavily than recall, while $F_1$ weights them equally in the harmonic mean. The historical experiments combined penalized F-score with alert rate under constraints and later optimized residual capture. [Historical experiments](HISTORICAL_EXPERIMENTS.md)

## Models and capacity policies

The EBM is fitted on the fold's training window, with seed 131, a maximum of 3,000 boosting rounds and four outer bags. In the corrected evaluation, the initial queue uses the highest EBM scores on the batch. A deterministic source-row order breaks score ties. Python's nearest-integer rounding with ties to even maps rates to counts.

- **Primary EBM** keeps the original first tier and provides the lower-volume reference.
- **Expanded EBM** continues down the original ranking to fill every remaining slot.
- **Evolved, single and greedy rules** rank matching residual cases by EBM score. If fewer cases match than there are slots, the remaining slots follow EBM ranking. If more cases match, EBM score orders the overflow cutoff. Greedy inclusion stops once adding a rule no longer improves validation capture.
- **Residual logistic regression** fits encoders and imputers on training data, then fits logistic coefficients on validation residuals. Its score prioritizes additional cases while retaining the same first tier.
- **Random control** draws eligible residual cases according to ten prespecified seeds. Reported averages summarize the results of those draws.

No EBM fallback slots were needed for evolved rules at +0.25% or +0.50% on these test months. EBM score still determined the initial queue and prioritized rule hits. [Corrected operating points](../results/corrected/matched_budget_results.csv)

## Historical replay protocol

The replay uses the original feature tables and saved residual policy, with the EBM refit in each historical training window. A validation-derived score cutoff transfers to test. As a result, the original first-tier size can depart from its nominal 0.5%. The exact-volume replay compares policies at the count the archived residual queue actually added. A second replay sets a fixed extra review count on top of the realized first tier. The replay is separated from the corrected run because its historically selected rules and cutoff carry the original methodological limitations. [Replay aggregates](../results/historical/matched_budget_results.csv)

## Measurement

The main estimand is the paired difference in true positives versus expanded EBM, in cases, at the same review count. Report total and additional capture, false positives, reviewed count, recall, precision, $F_1$, incremental precision, reviewer workload and unique capture for both policies. Separate the increase versus the original first tier from the comparison against the equal-capacity policy. [Statistical analysis](STATISTICAL_ANALYSIS.md) · [Reproducibility](REPRODUCIBILITY.md)
