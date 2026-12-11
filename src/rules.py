"""Fold-local rule construction and validation-only multi-objective NSGA-II."""

from dataclasses import dataclass
from itertools import combinations
from math import ceil
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Predicate:
    feature: str
    operator: str
    value: float | str | None

    def __post_init__(self):
        if self.operator not in {"<=", ">", "=", "missing"}:
            raise ValueError(f"Unsupported operator {self.operator}")
        if (self.value is None) != (self.operator == "missing"):
            raise ValueError("Only missing predicates may have an empty value")
        if isinstance(self.value, float) and not np.isfinite(self.value):
            raise ValueError("Predicate threshold must be finite")

    def mask(self, X: pd.DataFrame) -> np.ndarray:
        values = X[self.feature]
        if self.operator == "missing":
            return values.isna().to_numpy(dtype=bool)
        if self.operator == "=":
            result = values.eq(self.value)
        elif self.operator == "<=":
            result = values.le(self.value)
        else:
            result = values.gt(self.value)
        return (result & values.notna()).fillna(False).to_numpy(dtype=bool)

    def as_dict(self):
        return {"feature": self.feature, "operator": self.operator, "value": self.value}


@dataclass(frozen=True)
class Rule:
    conditions: tuple[Predicate, ...]

    def __post_init__(self):
        if not self.conditions:
            raise ValueError("A rule must have at least one predicate")
        if len(self.conditions) != len(set(self.conditions)):
            raise ValueError("A rule cannot contain duplicate predicates")

    def mask(self, X: pd.DataFrame) -> np.ndarray:
        result = np.ones(len(X), dtype=bool)
        for condition in self.conditions:
            result &= condition.mask(X)
        return result

    def as_dict(self):
        return {"all": [condition.as_dict() for condition in self.conditions]}

    @classmethod
    def from_dict(cls, data):
        return cls(tuple(Predicate(**condition) for condition in data["all"]))


def rule_hits(X: pd.DataFrame, rules: Iterable[Rule]) -> np.ndarray:
    result = np.zeros(len(X), dtype=bool)
    for rule in rules:
        result |= rule.mask(X)
    return result


@dataclass(frozen=True)
class RuleLibrary:
    rules: tuple[Rule, ...]
    training_months: tuple[int, ...]
    training_rows: int
    features: tuple[str, ...]

    def as_dict(self):
        return {
            "training_months": list(self.training_months),
            "training_rows": self.training_rows,
            "features": list(self.features),
            "rules": [rule.as_dict() for rule in self.rules],
        }


def _observed_scope(expected, observed, n_rows):
    expected = tuple(expected)
    if not expected or expected != tuple(sorted(set(expected))):
        raise ValueError("Month scope must be nonempty, sorted, and unique")
    observed = np.asarray(observed)
    if observed.shape != (n_rows,):
        raise ValueError("Observed months must be supplied for every row")
    if tuple(np.unique(observed)) != expected:
        raise ValueError("Observed row months do not match the declared scope")
    return expected


def assert_scope(library: RuleLibrary, train_months) -> None:
    if library.training_months != tuple(train_months):
        raise ValueError("Rule library was built for a different training scope")


def _binary_labels(y, n_rows):
    y = np.asarray(y)
    if y.shape != (n_rows,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected one binary target per row")
    return y.astype(bool)


def _predicates(X):
    for name, series in X.items():
        if series.isna().any():
            yield Predicate(name, "missing", None)
        observed = series.dropna()
        if pd.api.types.is_numeric_dtype(series):
            observed = observed[np.isfinite(observed)]
            unique = observed.unique()
            if len(unique) <= 12:
                for value in sorted(unique):
                    yield Predicate(name, "=", float(value))
            elif len(unique):
                cuts = observed.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).unique()
                for value in cuts:
                    yield Predicate(name, "<=", float(value))
                    yield Predicate(name, ">", float(value))
        else:
            for value in observed.value_counts().head(12).index:
                yield Predicate(name, "=", str(value))


def build_library(
    X_train: pd.DataFrame,
    y_train,
    *,
    max_rules: int = 96,
    scope: tuple[int, ...],
    observed_months,
) -> RuleLibrary:
    """Build supervised candidate conjunctions from training rows only."""
    scope = _observed_scope(scope, observed_months, len(X_train))
    y = _binary_labels(y_train, len(X_train))
    if not y.any() or y.all():
        raise ValueError("Training rows must contain both target classes")
    if max_rules < 2:
        raise ValueError("Candidate limit must be at least two")
    excluded = {"fraud_bool", "month", "row_id"}
    if excluded.intersection(X_train.columns):
        raise ValueError("Targets, months and row identifiers must not become rule features")
    if not X_train.columns.is_unique:
        raise ValueError("Feature names must be unique")

    prevalence = float(y.mean())
    min_support = max(4, ceil(len(X_train) * 0.001))
    min_fraud = min(5, int(y.sum()))

    def training_score(mask):
        support = int(mask.sum())
        if support < min_support:
            return None
        fraud = int(np.count_nonzero(mask & y))
        if fraud < min_fraud:
            return None
        # Shrink rates toward train prevalence and reward supported pockets.
        rate = (fraud + 40 * prevalence) / (support + 40)
        return (rate / prevalence, fraud, support)

    atoms = []
    for predicate in _predicates(X_train):
        score = training_score(predicate.mask(X_train))
        if score is not None:
            atoms.append((score, Rule((predicate,))))
    atoms.sort(key=lambda item: item[0], reverse=True)
    if not atoms:
        raise ValueError("No training predicate has sufficient support and fraud")

    seeds = [rule.conditions[0] for _, rule in atoms[:24]]
    mask_by_condition = {predicate: predicate.mask(X_train) for predicate in seeds}
    pairs = []
    for left, right in combinations(seeds, 2):
        if left.feature == right.feature:
            continue
        joint = mask_by_condition[left] & mask_by_condition[right]
        if np.array_equal(joint, mask_by_condition[left]) or np.array_equal(joint, mask_by_condition[right]):
            continue
        score = training_score(joint)
        if score is not None:
            pairs.append((score, Rule((left, right))))
    pairs.sort(key=lambda item: item[0], reverse=True)

    pair_count = min(len(pairs), max_rules // 2)
    chosen_atoms = atoms[:max_rules - pair_count]
    chosen_pairs = pairs[:max_rules - len(chosen_atoms)]
    return RuleLibrary(
        tuple(rule for _, rule in chosen_atoms + chosen_pairs),
        scope,
        len(X_train),
        tuple(X_train.columns),
    )


@dataclass(frozen=True)
class RuleSelection:
    evolved: tuple[Rule, ...]
    greedy: tuple[Rule, ...]
    simple: tuple[Rule, ...]
    by_size: dict[int, tuple[Rule, ...]]
    validation_tp: dict[str, int]
    validation_months: tuple[int, ...]
    expanded_validation_extra_tp: int

    def as_dict(self):
        def serialize(rules):
            return [rule.as_dict() for rule in rules]

        return {
            "evolved": serialize(self.evolved),
            "simple": serialize(self.simple),
            "greedy": serialize(self.greedy),
            "by_size": {str(k): serialize(v) for k, v in self.by_size.items()},
            "validation_tp": self.validation_tp,
            "validation_months": list(self.validation_months),
            "expanded_validation_extra_tp": self.expanded_validation_extra_tp,
        }


class _ValidationObjective:
    def __init__(self, library, X, y, residual_rank, extra_k):
        self.rule_count = len(library.rules)
        self.lengths = [len(rule.conditions) for rule in library.rules]
        self.y = y[residual_rank]
        self.k = extra_k
        self.hits = [
            np.flatnonzero(rule.mask(X)[residual_rank])[:extra_k]
            for rule in library.rules
        ]
        self.cache = {}
        self.expanded_tp = int(self.y[:extra_k].sum())

    def __call__(self, genome):
        cached = self.cache.get(genome)
        if cached is not None:
            return cached
        # Omitted atomic hits already have >=K earlier hits in the same rule,
        # so none can be among the earliest K positions of a rule union.
        hits = np.unique(np.concatenate([self.hits[i] for i in genome]))[:self.k]
        remaining = self.k - len(hits)
        tp = int(self.y[hits].sum())
        if remaining:
            first = np.ones(self.k, dtype=bool)
            first[hits[hits < self.k]] = False
            fill = np.flatnonzero(first)[:remaining]
            tp += int(self.y[fill].sum())
        cost = sum(self.lengths[i] for i in genome)
        self.cache[genome] = tp, cost
        return tp, cost

    def key(self, genome):
        tp, cost = self(genome)
        return -tp, cost, len(genome), genome


def _sort_fronts(objectives):
    """Vectorized dominance for two minimization objectives."""
    costs = np.asarray(objectives)
    no_worse = (costs[:, None] <= costs[None, :]).all(axis=2)
    better = (costs[:, None] < costs[None, :]).any(axis=2)
    dominates = no_worse & better
    incoming = dominates.sum(axis=0)
    unassigned = np.ones(len(costs), dtype=bool)
    fronts = []
    while unassigned.any():
        front = np.flatnonzero(unassigned & (incoming == 0))
        fronts.append(front)
        unassigned[front] = False
        incoming -= dominates[front].sum(axis=0)
    return fronts


def _ranks_and_distances(genomes, objective):
    values = np.array([(-tp, cost) for tp, cost in map(objective, genomes)])
    fronts = _sort_fronts(values)
    ranks = np.zeros(len(genomes), dtype=int)
    distances = np.zeros(len(genomes), dtype=float)
    for rank, front in enumerate(fronts):
        ranks[front] = rank
        if len(front) <= 2:
            distances[front] = np.inf
            continue
        for j in range(values.shape[1]):
            order = front[np.argsort(values[front, j], kind="stable")]
            span = values[order[-1], j] - values[order[0], j]
            if span:
                distances[order[[0, -1]]] = np.inf
                distances[order[1:-1]] += (
                    values[order[2:], j] - values[order[:-2], j]
                ) / span
    return ranks, distances


def _evolve(objective, max_size, population, generations, seed, simple):
    rng = np.random.default_rng(seed)
    universe = np.arange(objective.rule_count)
    max_size = min(max_size, len(universe))

    def sample(values, size):
        return tuple(sorted(map(int, rng.choice(values, size, replace=False))))

    parents = [simple]
    while len(parents) < population:
        parents.append(sample(universe, int(rng.integers(1, max_size + 1))))

    def tournament(ranks, distances):
        competitors = rng.integers(len(ranks), size=2)
        return parents[min(competitors, key=lambda i: (ranks[i], -distances[i], i))]

    def mate(left, right):
        merged = sorted(set(left) | set(right))
        size = min(max_size, len(merged), max(len(left), len(right)))
        child = set(sample(merged, size))
        if rng.random() < 0.40:
            move = rng.choice(("add", "drop", "replace"))
            spare = sorted(set(universe) - child)
            if move == "drop" and len(child) > 1:
                child.remove(int(rng.choice(sorted(child))))
            elif move == "add" and len(child) < max_size and spare:
                child.add(int(rng.choice(spare)))
            elif move == "replace" and spare:
                child.remove(int(rng.choice(sorted(child))))
                child.add(int(rng.choice(spare)))
        return tuple(sorted(child))

    best = min(parents, key=objective.key)
    for _ in range(generations):
        ranks, distances = _ranks_and_distances(parents, objective)
        offspring = []
        for _ in range(population):
            left = tournament(ranks, distances)
            right = tournament(ranks, distances)
            offspring.append(mate(left, right) if rng.random() < 0.70 else mate(left, left))
        combined = list(dict.fromkeys(parents + offspring))
        ranks, distances = _ranks_and_distances(combined, objective)
        indices = sorted(
            range(len(combined)),
            key=lambda i: (ranks[i], -distances[i], objective.key(combined[i])),
        )
        parents = [combined[i] for i in indices[:population]]
        best = min([best, *parents], key=objective.key)
    return best


def search(
    library: RuleLibrary,
    X_val: pd.DataFrame,
    y_val,
    primary_rank,
    primary_k: int,
    extra_k: int,
    *,
    seed: int,
    population: int = 32,
    generations: int = 16,
    max_size: int = 4,
    valid_months,
    observed_months,
) -> RuleSelection:
    """Select greedy and evolved policies on validation under exactly matched review."""
    scope = _observed_scope(valid_months, observed_months, len(X_val))
    if max(library.training_months) >= min(scope):
        raise ValueError("Validation must follow rule-library training")
    if tuple(X_val.columns) != library.features:
        raise ValueError("Validation feature schema must match the rule library")
    y = _binary_labels(y_val, len(X_val))
    rank = np.asarray(primary_rank)
    if rank.shape != (len(y),) or not np.issubdtype(rank.dtype, np.integer):
        raise ValueError("Primary rank must be an integer permutation of rows")
    if not np.array_equal(np.sort(rank), np.arange(len(y))):
        raise ValueError("Primary rank must be an integer permutation of rows")
    if primary_k < 0 or extra_k < 0 or primary_k + extra_k > len(y):
        raise ValueError("Invalid validation capacity")
    if population < 2 or generations < 1 or max_size < 1:
        raise ValueError("Invalid NSGA-II settings")

    objective = _ValidationObjective(library, X_val, y, rank[primary_k:], extra_k)
    simple = min(((i,) for i in range(objective.rule_count)), key=objective.key)
    by_size = {1: simple}
    for size in sorted({2, max_size} & set(range(2, max_size + 1))):
        by_size[size] = _evolve(objective, size, population, generations, seed + size, simple)

    greedy = ()
    best_tp = objective.expanded_tp
    for _ in range(max_size):
        choices = [
            tuple(sorted((*greedy, i))) for i in range(objective.rule_count) if i not in greedy
        ]
        if not choices:
            break
        best = min(choices, key=objective.key)
        new_tp, _ = objective(best)
        if new_tp <= best_tp:
            break
        best_tp, greedy = new_tp, best

    def resolve(indices):
        return tuple(library.rules[i] for i in indices)

    evolved = by_size[max_size]
    return RuleSelection(
        resolve(evolved),
        resolve(greedy),
        resolve(simple),
        {size: resolve(genome) for size, genome in by_size.items()},
        {"evolved": objective(evolved)[0], "simple": objective(simple)[0], "greedy": best_tp,
         **{f"max_size_{size}": objective(genome)[0] for size, genome in by_size.items()}},
        scope,
        objective.expanded_tp,
    )

