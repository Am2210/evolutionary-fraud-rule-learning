# Statistical analysis

## Estimand

Let $A_i$ indicate that a policy reviews application $i$, let $B_i$ indicate that expanded EBM reviews it, and let $Y_i$ be its fraud label. The paired capture difference in cases is the sum of $Y_i(A_i - B_i)$ over applications in a fixed test cohort. Both policies use exactly the same count of reviews. At a common count, every additional true positive displaces one false positive.

The difference can also be read as policy-only fraud captures minus expanded-EBM-only fraud captures. Joint captures cancel. The original first-tier cohort is common to both policies, so discordance arises in the additional slots. Additional capture relative to the original smaller queue is a separate measure. Pooled totals sum counts across the nonoverlapping months. Pooled rates divide pooled numerators by pooled denominators. Historical means over folds weight each month equally.

## Paired intervals

Each bootstrap replicate resamples application pairs within each test month, keeping the two review indicators with the same label and holding the fitted policies fixed. The implementation groups equal paired contributions and draws multinomial frequencies, which is equivalent to resampling rows for this statistic. It generates 3,000 replicates and takes the 2.5th and 97.5th percentiles. The pooled interval preserves fold sizes by summing contributions from all three month-specific draws. For the average of the ten random controls, the interval conditions on the saved seed set through the row-wise mean alert indicator.

These intervals quantify variation in paired capture within the observed test cohorts. They omit uncertainty from refitting, variant choice, search redesign, future drift or dependencies among applications. The study uses no prespecified equivalence margin or multiple-comparison correction. A zero-containing interval does not establish equivalence. The corrected protocol uses previously explored months, so its interval does not turn this study into an independent prospective validation. [Limitations](LIMITATIONS.md)

## How to read the primary comparisons

- **Historical exact realized volume, nominal +0.50%.** At 3,376 total reviews, evolved rules captured 588 frauds and expanded EBM captured 718. Relative to the initial EBM queue, the added counts were 116 and 246. The matched difference was **−130** cases, with a conditional 95% paired interval of **−166 to −95**. These are historical policies whose selection issues remain. [Replay aggregate](../results/historical/matched_budget_results.csv)
- **Corrected +0.25%.** At 2,918 total reviews, evolved rules captured 646 frauds and expanded EBM captured 651. Additional capture was 130 versus 135, with a paired difference of **−5**, interval **−25 to +15**. The month-5, month-6 and month-7 differences were −5, +3 and −3. Policy-only/expanded-only capture was 51/56.
- **Corrected +0.50%.** At 3,890 total reviews, evolved rules captured 773 frauds and expanded EBM captured 788. Additional capture was 257 versus 272, with a paired difference of **−15**, interval **−39 to +8**. The month-5, month-6 and month-7 differences were −12, +7 and −10. The policies uniquely captured 62 and 77 frauds, respectively.
- **Comparator and complexity sensitivity.** The conventional residual classifier captured 124 and 233 additional cases at the primary corrected capacities, while greedy selection captured 125 and 254. A single validation-selected conjunction captured 119 and 257. The original EBM ordering led at every pooled operating point, yet the evolutionary policy's comparison to other residual methods depended on capacity and policy size. Larger rulesets did not consistently help. [Corrected aggregates](../results/corrected/matched_budget_results.csv) · [Fold metrics](../results/corrected/fold_level_results.csv)

[Paired uncertainty figure](../figures/04_paired_uncertainty.png) · [Complementary coverage figure](../figures/05_complementary_coverage.png) · [Complexity figure](../figures/06_rule_complexity.png)
