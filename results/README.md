# Archived aggregate evidence

These CSVs are versioned snapshots from the Variant IV study. The two directories identify the evaluation protocol. The current pipeline writes regenerated results into an ignored output directory, separate from these snapshots.

## Historical

- [Conventional benchmarks](historical/baseline_benchmarks.csv) and [monthly profile](historical/monthly_target_profile.csv) contain the month-7 OOT and dataset-level summaries.
- [Standalone matching](historical/standalone_matched_summary.csv) and [hybrid summary](historical/hybrid_ebm_summary.csv) capture the exact-volume negative findings.
- [Baseline ablation](historical/baseline_shortcut_ablation.csv), [residual ablation](historical/residual_shortcut_ablation.csv), [cross-baseline](historical/residual_cross_baseline.csv), [bootstrap intervals](historical/residual_bootstrap.csv), [coevolution](historical/residual_coevolution.csv), [seed stability](historical/multiseed_stability.csv) and [size sweep](historical/ruleset_size_sweep.csv) preserve aggregate exploratory evidence.
- [Historical replay aggregates](historical/matched_budget_results.csv), [fold results](historical/fold_level_results.csv) and [reconciliation](historical/replay_reconciliation.csv) use the same newly refitted EBM ranking per fold. The fixed-extra scenario uses the intended additional count. The historical-volume scenario gives every comparator the actual number of second-tier reviews reproduced from archived rules.

## Corrected

- [Pooled metrics](corrected/matched_budget_results.csv) and [fold metrics](corrected/fold_level_results.csv) report the fold-local, fixed-capacity evaluation.
- [Subgroup analysis](corrected/subgroup_results.csv) separates disjoint encoded age groups by policy, budget and fold. [Age-boundary sensitivity](corrected/subgroup_age_boundary_sensitivity.csv) regroups the same frozen alerts using the alternate official convention.
- [Random comparator replicates](corrected/random_seed_results.csv) preserve the 10 predefined random draws per fold and budget. The corresponding per-policy mean can contain fractional TP and FP.

`tp` and `fp` describe the entire policy queue. `extra_tp` and `incremental_precision` isolate the second tier. `delta_tp_vs_expanded` compares with the same fitted EBM at identical total review volume in the expanded policies. `policy_only_tp` and `expanded_only_tp` count fraud caught exclusively by either policy. Original EBM rows show the lower-volume reference and are excluded from same-capacity interval inference. Blank cells mark quantities that are undefined or inapplicable.

The [archive provenance](archive_provenance.json) records the full evaluation settings. Candidate rules, source records, private model artifacts, labels and individual predictions have been excluded. See the [statistical analysis](../docs/STATISTICAL_ANALYSIS.md) before interpreting intervals or comparing across protocols.
