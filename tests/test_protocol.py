import unittest

import numpy as np
import pandas as pd

from src.data import Fold, Preprocessor, age_groups
from src.metrics import augment, evaluate, mask_at, paired_bootstrap
from src.scoring import ordered, rate_count


class CapacityTests(unittest.TestCase):
    def test_deterministic_tied_scores(self):
        rank = ordered(np.array([0.2, 0.9, 0.9, 0.4]), np.array([100, 9, 4, 7]))
        self.assertEqual(rank.tolist(), [2, 1, 3, 0])
        self.assertEqual(rate_count(0.005, 106_000), 530)

    def test_no_labels_in_overflow_or_fallback(self):
        rank = np.arange(8)
        primary = mask_at(rank, 2)
        hits = np.array([True, True, False, False, True, True, True, False])
        overflow, count = augment(primary, rank, 2, hits)
        self.assertEqual(np.flatnonzero(overflow).tolist(), [0, 1, 4, 5])
        self.assertEqual(count, 2)
        fallback, count = augment(primary, rank, 4, hits)
        self.assertEqual(np.flatnonzero(fallback).tolist(), [0, 1, 2, 4, 5, 6])
        self.assertEqual(count, 3)

    def test_infeasible_capacity_rejected(self):
        with self.assertRaises(ValueError):
            augment(mask_at(np.arange(3), 2), np.arange(3), 2)

    def test_paired_tp_accounting_and_zero_variance(self):
        y = np.array([1, 0, 1, 0], dtype=bool)
        base = np.array([True, False, False, False])
        rule = np.array([True, False, True, False])
        expanded = np.array([True, True, False, False])
        row = evaluate(y, rule, base, expanded)
        self.assertEqual((row["delta_tp_vs_expanded"], row["policy_only_tp"],
                          row["expanded_only_tp"], row["extra_tp"]), (1, 1, 0, 1))
        draws = paired_bootstrap(y, rule, rule, np.random.default_rng(1), 100)
        self.assertTrue((draws == 0).all())


class TemporalTests(unittest.TestCase):
    def test_fold_rejects_temporal_overlap(self):
        with self.assertRaises(ValueError):
            Fold.from_config({"id": 1, "train": [0, 1], "validation": [1], "test": [2]})

    def test_transform_state_depends_only_on_train(self):
        train = pd.DataFrame({"month": [0] * 60, "fraud_bool": [0, 1] * 30,
                              "customer_age": [30, 60] * 30, "device_os": ["a"] * 30 + ["b"] * 30})
        test = train.iloc[:2].assign(month=1, device_os="future")
        proc = Preprocessor.fit(train, (0,))
        self.assertEqual(proc.transform(test)["device_os"].tolist(), ["__OTHER__"] * 2)
        self.assertTrue({"month", "fraud_bool"}.isdisjoint(proc.columns))
        with self.assertRaises(ValueError):
            Preprocessor.fit(pd.concat([train, test]), (0,))

    def test_age_boundary(self):
        self.assertEqual(age_groups([49, 50, 51, float("nan")]).tolist(),
                         ["<=50", "<=50", ">50", "unknown"])
