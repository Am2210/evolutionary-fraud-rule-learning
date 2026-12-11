"""Budget policies and paired fixed-policy uncertainty."""
import numpy as np


def mask_at(rank, k):
    rank = np.asarray(rank)
    if not 0 <= k <= len(rank):
        raise ValueError("Review capacity is out of bounds")
    mask = np.zeros(len(rank), dtype=bool)
    mask[rank[:k]] = True
    return mask


def augment(primary, priority, extra_k, hits=None):
    """Take residual candidates in priority order; fill shortages using that order."""
    residual = priority[~primary[priority]]
    if not 0 <= extra_k <= len(residual):
        raise ValueError("Extra review capacity is out of bounds")
    if hits is None:
        selected = residual[:extra_k]
        chosen_hits = 0
    else:
        offered = hits[residual]
        selected_hits = residual[offered][:extra_k]
        selected = np.concatenate((selected_hits, residual[~offered][:extra_k - len(selected_hits)]))
        chosen_hits = len(selected_hits)
    mask = primary.copy()
    mask[selected] = True
    if int(mask.sum()) != int(primary.sum()) + extra_k:
        raise ValueError("Ranking does not yield the requested unique review count")
    return mask, chosen_hits


def safe_divide(num, den):
    return float(num / den) if den else np.nan


def rates(values):
    tp, fp, fraud = [values[name] for name in ("tp", "fp", "fraud")]
    values.update(
        precision=safe_divide(tp, values["total_reviews"]),
        recall=safe_divide(tp, fraud),
        f1=safe_divide(2 * tp, values["total_reviews"] + fraud),
        incremental_precision=safe_divide(values["extra_tp"], values["extra_reviews"]),
        reviews_per_extra_tp=safe_divide(values["extra_reviews"], values["extra_tp"]),
        fpr=safe_divide(fp, values["n"] - fraud),
        review_rate=safe_divide(values["total_reviews"], values["n"]),
        residual_review_rate=safe_divide(values["extra_reviews"], values["n"] - values["primary_reviews"]),
    )
    return values


COUNT_FIELDS = (
    "n", "fraud", "total_reviews", "tp", "fp", "primary_reviews", "extra_reviews",
    "extra_tp", "delta_tp_vs_expanded", "policy_only_tp", "expanded_only_tp",
    "rule_hits", "fallback_reviews",
)


def evaluate(y, mask, primary, expanded, rule_hits=np.nan, fallback=np.nan):
    y, selected, base, comparator = (np.asarray(x, dtype=float) for x in (y, mask, primary, expanded))
    tp = np.dot(y, selected)
    n_reviews = selected.sum()
    return rates(dict(
        n=len(y), fraud=int(y.sum()), total_reviews=n_reviews, tp=tp, fp=n_reviews - tp,
        primary_reviews=base.sum(), extra_reviews=(selected - base).sum(),
        extra_tp=np.dot(y, selected - base), delta_tp_vs_expanded=np.dot(y, selected - comparator),
        policy_only_tp=np.dot(y * (1 - comparator), selected),
        expanded_only_tp=np.dot(y * comparator, 1 - selected),
        rule_hits=rule_hits, fallback_reviews=fallback,
    ))


def paired_bootstrap(y, mask, expanded, rng, repetitions):
    """Equivalent to resampling application rows for a paired TP-count difference."""
    per_row = np.asarray(y, dtype=float) * (np.asarray(mask, dtype=float) - expanded)
    values, counts = np.unique(per_row, return_counts=True)
    return rng.multinomial(len(y), counts / len(y), size=repetitions) @ values


def bounds(draws):
    return dict(zip(("delta_tp_ci_low", "delta_tp_ci_high"), np.quantile(draws, [0.025, 0.975])))
