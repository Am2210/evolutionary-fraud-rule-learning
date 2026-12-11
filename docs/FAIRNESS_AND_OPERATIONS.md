# Fairness and operations

A reviewer sees an application assigned to a queue. This analysis therefore evaluates subgroup review rate alongside error rates and captures. The target is observed simulated fraud, and an alert represents a hypothetical review. The study does not observe the downstream decision, actual harm, time spent per review or the monetary benefit of a caught case.

## Denominators and cohort definitions

- **Review rate** divides group alerts by all applications in that group.
- **True-positive rate (TPR)** divides alerted fraud by all labeled fraud in the group.
- **False-positive rate (FPR)** divides alerted nonfraud by all labeled nonfraud in the group.
- **Additional review share** divides new review allocations by all group applications.
- **Reviews per additional capture** divides second-tier reviews by second-tier true positives. Lower is less work per detected fraud at the observed operating point.

The BAF paper and variant generator define the boundary as encoded age ≤50 versus >50. The released empirical notebook uses <50 versus ≥50. Because 148,068 of the pooled test rows had encoded age 50, that convention changes the group mix. The sensitivity analysis recomputes group summaries on the same alert sets under both definitions. These are encoded group bins on synthetic applications. [BAF benchmark paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html) · [Variant generation notebook](https://github.com/feedzai/bank-account-fraud/blob/main/notebooks/generate_dataset_variants.ipynb) · [Benchmark evaluation notebook](https://github.com/feedzai/bank-account-fraud/blob/main/notebooks/empirical_results.ipynb)

## Corrected subgroup comparisons

At +0.50%, the share reviewed under expanded EBM was **0.69%** for the ≤50 group and **3.17%** for the >50 group. With evolved rules these rates were **0.70%** and **3.12%**. The absolute TPR gap narrowed from **19.14** to **16.61 percentage points**, while the FPR gap changed from **2.03** to **2.01 points**. The underlying capture distribution explains the direction. The evolved policy caught six more frauds in the ≤50 group and 21 fewer in the >50 group, yielding 15 fewer pooled captures.

At +0.25%, the rules slightly widened the absolute TPR gap from **16.11** to **16.84 points** under the same definition. Reassigning encoded age 50 changed both rates and gap magnitude. At +0.50%, for example, the expanded-versus-evolved TPR gaps changed from 19.14/16.61 points under the paper boundary to 21.05/20.44 under the notebook boundary. Both the direction and practical size of a policy trade-off depend on the outcome and operating point. The tables report group denominators and folds to support further inspection. [Subgroup aggregates](../results/corrected/subgroup_results.csv) · [Alternate age boundary](../results/corrected/subgroup_age_boundary_sensitivity.csv)

## Reviewer workload and alert explanations

At +0.25%, evolved rules used **7.48** additional reviews per additional fraud, versus **7.21** for expanded EBM. At +0.50%, those ratios were **7.57** and **7.15**. The common count at the larger operating point was 1,945 additional reviews. The evolutionary policy selected all 1,945 through rule hits, yet still relied on EBM score to order matching cases and determine initial alerts. Explanations attach to the predicates that offered a candidate for review. They do not reveal the mechanism of fraud or explain the eventual adverse decision.

The results offer descriptive diagnostics for a controlled benchmark, with differences that can reflect prevalence, feature availability, ranking and proxy behavior. The analysis does not establish equitable deployment, measured workflow cost or regulatory compliance. [Fairness and workload figure](../figures/07_fairness_and_workload.png)
