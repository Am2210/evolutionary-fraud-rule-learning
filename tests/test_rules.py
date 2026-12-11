import itertools
import unittest

import numpy as np
import pandas as pd

from src.rules import (
    Predicate,
    Rule,
    RuleLibrary,
    _ValidationObjective,
    _sort_fronts,
    assert_scope,
    build_library,
    rule_hits,
    search,
)


class TypedRuleTest(unittest.TestCase):
    def test_rule_roundtrip_and_missing_semantics(self):
        X = pd.DataFrame({"amount": [100.0, 100.1, np.nan, 150.0], "kind": ["x", "x", "x", "z"]})
        rule = Rule((Predicate("amount", ">", 100.05), Predicate("kind", "=", "x")))
        restored = Rule.from_dict(rule.as_dict())
        self.assertEqual(rule, restored)
        np.testing.assert_array_equal(restored.mask(X), [False, True, False, False])
        missing = Rule((Predicate("amount", "missing", None),))
        np.testing.assert_array_equal(
            rule_hits(X, [restored, missing]), [False, True, True, False]
        )

    def test_training_provenance_and_validation_chronology(self):
        X = pd.DataFrame({"amount": np.arange(30), "channel": ["web", "other"] * 15})
        y = np.arange(30) % 2
        with self.assertRaisesRegex(ValueError, "declared scope"):
            build_library(X, y, scope=(0,), observed_months=np.repeat(1, len(X)))
        library = build_library(X, y, scope=(0,), observed_months=np.zeros(len(X)))
        with self.assertRaisesRegex(ValueError, "different training scope"):
            assert_scope(library, (1,))
        with self.assertRaisesRegex(ValueError, "must follow"):
            search(
                library, X, y, np.arange(len(X)), 3, 3, seed=6,
                valid_months=(0,), observed_months=np.zeros(len(X)),
            )
        with self.assertRaisesRegex(ValueError, "must not become rule features"):
            build_library(
                X.assign(month=0), y, scope=(0,), observed_months=np.zeros(len(X)),
            )

    def test_caps_and_reproducible_selection(self):
        X = pd.DataFrame({"amount": np.arange(30), "channel": ["web", "other"] * 15})
        y = np.arange(30) % 2
        library = build_library(X, y, scope=(0,), observed_months=np.zeros(len(X)))
        kwargs = dict(
            seed=8, valid_months=(1,), observed_months=np.ones(len(X)), max_size=4,
            population=8, generations=3,
        )
        selection = search(library, X, y, np.arange(len(X)), 2, 4, **kwargs)
        self.assertEqual(selection, search(library, X, y, np.arange(len(X)), 2, 4, **kwargs))
        self.assertEqual(set(selection.by_size), {1, 2, 4})
        for size, ruleset in selection.by_size.items():
            self.assertLessEqual(len(ruleset), size)
        self.assertGreaterEqual(
            selection.validation_tp["greedy"], selection.expanded_validation_extra_tp
        )
        for rank in [np.zeros(len(X), dtype=int), np.arange(len(X), dtype=float)]:
            with self.assertRaisesRegex(ValueError, "permutation"):
                search(library, X, y, rank, 2, 4, **kwargs)

    def test_compressed_objective_equals_full_masks(self):
        rng = np.random.default_rng(4)
        X = pd.DataFrame({"x": rng.integers(0, 6, 100), "z": rng.integers(0, 6, 100)})
        y = rng.random(100) < 0.25
        rules = tuple(Rule((Predicate("x", "=", float(i)),)) for i in range(6))
        rules += (Rule((Predicate("z", ">", 0.0),)),)
        library = RuleLibrary(rules, (0,), len(X), tuple(X.columns))
        residual_rank = rng.permutation(len(X))[7:]
        for k in (0, 1, 4, 30):
            objective = _ValidationObjective(library, X, y, residual_rank, k)
            for genome in itertools.combinations(range(len(rules)), 3):
                hits = rule_hits(X, [rules[i] for i in genome])
                enqueue = [idx for idx in residual_rank if hits[idx]]
                enqueue += [idx for idx in residual_rank if not hits[idx]]
                expected_tp = int(y[enqueue[:k]].sum())
                self.assertEqual(objective(genome), (expected_tp, len(genome)))

    def test_pareto_ties_and_tradeoffs(self):
        fronts = _sort_fronts([(-3, 1), (-4, 2), (-4, 2), (-3, 2), (-2, 1)])
        self.assertEqual([list(front) for front in fronts], [[0, 1, 2], [3, 4]])


if __name__ == "__main__":
    unittest.main()

