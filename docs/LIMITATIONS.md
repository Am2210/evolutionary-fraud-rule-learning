# Limitations and next research steps

## What the evidence supports

The benchmark demonstrates how interpretable rules change the composition of a capacity-limited queue. Under the historical-policy replay, the added rules recovered fraud from outside the original queue while EBM expansion caught substantially more at the same volume. In the fold-local corrected experiment, evolved rules came closer to expanded EBM and captured some different cases. Pooled point estimates favored expanded EBM throughout, and the corrected main intervals included zero. A portfolio claim about evaluating complementary coverage and queue opportunity cost is supported on this benchmark.

## Where the evidence stops

- **Synthetic benchmark and previously explored months.** BAF Variant IV models application-fraud dynamics and changing group prevalence using a synthetic generator. Months 5–7 have only three test blocks and were examined in the earlier project. The benchmark does not establish how the policy transfers to independent lenders, time periods, products or fraud types.
- **Batch capacity.** Top-K selection enforces an exact workload offline. Operations may face continuously arriving queues, variable staffing and deadlines. The test does not measure waiting time, investigator consistency, manual-review costs, fraud loss or interventions.
- **Conditional uncertainty.** The paired intervals keep policies and data periods fixed. They do not establish equivalence, account for entity-level clustering or quantify variation from new temporal folds and refits. Budget and complexity sweeps are descriptive.
- **Historical selection and cap drift.** Some original candidates used information outside the appropriate training block or were prioritized using test behavior. A transferred validation threshold may realize a different alert count in each month. The replay measures a fairer workload comparison for the archived policies and retains their exploratory status.
- **Policy interpretability.** A short typed predicate can explain why a case was eligible. EBM scoring and the ranking among hits still affect the outcome. A compact ruleset or a stable feature family does not establish causal reasoning, robustness across periods or actionable knowledge about an applicant.
- **Subgroup evidence.** Age is encoded and shows sensitivity to the group boundary, prevalence, and review allocation. Group averages omit individual and intersectional effects, subgroup outcome differences after investigation, and other relevant protected dimensions.
- **Release scope.** This package contains the corrected research implementation and aggregate evidence. Recreating every exploratory historical experiment requires the original feature tables, rule artifacts, selection provenance and software environment. Those underlying materials are outside this package. [Research audit](RESEARCH_AUDIT.md)

## What to test next

1. Lock the candidate scope, selection objective, capacity buffers, age definitions and primary contrasts before independent testing.
2. Use BAF Variant V as a benchmark transfer test for changing separability. The variants share a synthetic source model, so pursue a separate time range or independent governed application cohort for external confirmation. [BAF benchmark paper](https://proceedings.neurips.cc/paper_files/paper/2022/hash/d9696563856bd350e4e7ac5e5812f23c-Abstract-Datasets_and_Benchmarks.html)
3. Compare queue allocation under temporal and investigator-capacity shifts, with subgroup-aware evaluation, operational utilities and where possible a prospective or shadow-mode design.
