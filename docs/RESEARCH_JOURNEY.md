# Research journey

The study asks whether intelligible evolutionary rules can complement fraud models when the number of cases investigators can review is fixed. The development moved from finding high-risk patterns to determining whether the flagged cases justified spending scarce review slots.

## From benchmark exploration to a model yardstick

Early prototypes used data from the public Bank Account Fraud benchmark. They explored mutual-information screening, numeric thresholds, single-conjunction search, and coevolving rule pools. The first “time-ordered” split sorted applications by month and then split by row count, which placed portions of some months on both sides of a boundary. Its stratified counterpart mixed periods by design. These runs helped frame the problem and exposed sentinel and feature-engineering problems.

The formal data audit found 11,030 fraud labels among 1,000,000 synthetic applications over eight encoded months. Monthly fraud prevalence ranged from 0.733% to 1.568%. Population stability, changing group prevalence and subgroup lift gave the team a reason to test with whole-month forward splits. A random-split control illustrated why a temporally mixed evaluation looked easier. The staged preprocessing removed a constant field, handled sentinel codes and created missingness flags and domain-derived features. A second pass repaired the email-risk direction and addressed false signal caused by imputation in the address-stability ratio.

Historical model benchmarking used balanced logistic regression, a depth-limited decision tree, an Explainable Boosting Machine (EBM) and XGBoost. On the month-7 out-of-time holdout, EBM led in average precision and ROC AUC. Interaction screening then compared joint fraud rates with marginal effects and required support before candidate pairs entered the rule search. Its categories described heuristic screens, so a surviving pair remained an association. [Historical experiments](HISTORICAL_EXPERIMENTS.md) · [Historical benchmarks](../results/historical/baseline_benchmarks.csv)

## From single rules to model–rule combinations

The first genetic search optimized precision-weighted $F_{0.5}$ and alert rate. A second search moved to balanced $F_1$, added a recall floor, and changed the shortcut and filler penalties. Each used non-dominated sorting, crowding and variation of typed predicates. The two Pareto fronts supplied 41 standalone comparisons. Logistic regression, EBM and XGBoost each beat all 41 rules when each model received the same number of review slots as the rule.

A follow-up let a case trigger any conjunction within an OR-of-AND ruleset. The search could combine conditions that covered different parts of the residual risk distribution. Fixed-budget hybrids then tested two placements for those rule hits. An override sent rule hits to the front of the same queue, while a score boost raised their priority within the model ranking. The EBM override lost on average at each tested budget. The boost lost on average at the first three and was effectively flat at the largest. Giving rule-triggered cases priority had an opportunity cost whenever they displaced higher-yield applications.

## From added review volume to an equal-capacity counterfactual

The historical residual design preserved the initial EBM queue and searched for rules that caught fraud among the remaining cases. At the headline nominal setting, the rules recovered 116 additional cases over 1,521 extra reviews. Shortcut ablation and a cross-baseline check tested how much of that added-volume recovery persisted when the available features or primary model changed. Bootstrap estimates characterized row-level variability given the selected policies. Multi-seed checks examined search stability. Cooperative coevolution and ruleset-size sweeps tested alternatives, with no consistent benefit from additional search or rule complexity.

The audit separated two questions that the original result could otherwise conflate. Adding a queue can catch cases missed by a smaller queue. Choosing which new applications to review requires comparing against the next cases in the model ranking. An archived configuration can also reproduce its counts while carrying the original selection limitations. The historical replay matched the saved configuration and review volume and answered the capacity question using the same EBM score ordering.

## Corrected evaluation and operational interpretation

The corrected pipeline rebuilt candidate rules independently in each training window and froze validation-selected policies before test outcomes. Each strategy kept the same primary queue and same exact count of additional slots. Evolved rules sometimes reached different true positives, but pooled expansion of the original EBM ranking caught more at all evaluated budgets. At +0.50% capacity, an independently selected single rule matched the evolved policy's total capture. The reviewer-workload and age-group results surface trade-offs that cannot be read from pooled capture alone. [Corrected results](../results/corrected/matched_budget_results.csv) · [Fairness and operations](FAIRNESS_AND_OPERATIONS.md)

The completed sequence includes unfavorable comparisons and uncertainty. It supports an applied research portfolio on evaluation design, interpretable policies and capacity allocation on a public benchmark. The months used for the corrected evaluation were already explored, which limits independent confirmation. [Experiment registry](EXPERIMENT_REGISTRY.csv) · [Research audit](RESEARCH_AUDIT.md)
