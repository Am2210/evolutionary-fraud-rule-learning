"""Independently reconcile a local regenerated run with its frozen alert masks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import sha256
from .scoring import ordered, rate_count
from .metrics import COUNT_FIELDS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def verify(root):
    manifest = json.loads((root / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["metric_sha256"].items():
        require(sha256(root / filename) == expected, f"Metric artifact changed: {filename}")
    fold_rows = pd.read_csv(root / "FOLD_LEVEL_RESULTS.csv")
    seed_rows = pd.read_csv(root / "results" / "random_seed_results.csv")
    metadata = manifest["score_and_freeze_lineage"]
    mask_rows = 0
    for source in metadata:
        freeze_path = root / source["frozen_file"]
        row_path = root / source["row_alert_file"]
        require(sha256(freeze_path) == source["frozen_sha256"], "Frozen plan changed")
        require(sha256(row_path) == source["row_alert_sha256"], "Alert file changed")
        plan = json.loads(freeze_path.read_text(encoding="utf-8"))
        data = pd.read_parquet(row_path)
        y = data["fraud_bool"].to_numpy(dtype=bool)
        rank = ordered(data["ebm_score"].to_numpy(), data["row_id"].to_numpy())
        k_rows = fold_rows[(fold_rows["mode"] == source["mode"]) & (fold_rows["fold"] == plan["fold"])]
        require(data["row_id"].is_unique, "Duplicate row IDs")
        require(set(data["month"]) == set(plan["test_months"]), "Unexpected evaluation months")
        require(max(plan["training_months"]) < min(plan["validation_months"]) < min(plan["test_months"]),
                "Leakage in saved temporal metadata")
        for point in plan["operating_points"]:
            cap = point["extra_rate"]
            for scenario, extra in point["extra_k_by_scenario"].items():
                prefix = f"{scenario}_{round(cap * 10000):04d}bp"
                primary = data[f"{prefix}_primary_ebm"].to_numpy()
                expected_primary = np.zeros(len(data), dtype=bool)
                expected_primary[rank[:rate_count(plan["primary_rate"], len(data))]] = True
                require(np.array_equal(primary, expected_primary), "Incorrect frozen primary queue")
                expanded = np.zeros(len(data), dtype=bool)
                expanded[rank[:int(primary.sum()) + extra]] = True
                require(np.array_equal(expanded, data[f"{prefix}_expanded_ebm"]),
                        "Expanded comparator is not the top K of the same EBM")
                group = k_rows[np.isclose(k_rows["extra_rate"], cap) & (k_rows["scenario"] == scenario)]
                for name, expected in point["test_mask_sha256"][scenario].items():
                    require(fingerprint(data[f"{prefix}_{name}"].to_numpy()) == expected,
                            f"Frozen mask mismatch: {prefix}/{name}")
                expected_names = {name for name in point["test_mask_sha256"][scenario]
                                  if not name.startswith("random_") or name == "random_mean"}
                require(len(group) == len(expected_names) and set(group["policy"]) == expected_names,
                        "Fold policy grid is incomplete or duplicated")
                for row in group.itertuples():
                    mask = data[f"{prefix}_{row.policy}"].to_numpy()
                    k = int(primary.sum()) + (0 if row.policy == "primary_ebm" else extra)
                    require(np.isclose(mask.sum(), k), f"Review count mismatch: {row.policy}")
                    require(np.all(mask[primary] == 1), f"First tier dropped rows: {row.policy}")
                    tp = mask[y].sum()
                    require(np.isclose(tp, row.tp) and np.isclose(k - tp, row.fp), "TP or FP mismatch")
                    require(np.isclose(tp - expanded[y].sum(), row.delta_tp_vs_expanded), "Paired TP mismatch")
                    require(np.isclose(row.policy_only_tp - row.expanded_only_tp, row.delta_tp_vs_expanded),
                            "Discordant TP do not reconcile")
                    mask_rows += 1
                per_seed = seed_rows[(seed_rows["mode"] == source["mode"]) & (seed_rows["fold"] == plan["fold"])
                                     & np.isclose(seed_rows["extra_rate"], cap) & (seed_rows["scenario"] == scenario)]
                individual_seed_masks = []
                for row in per_seed.itertuples():
                    mask = data[f"{prefix}_random_{int(row.run_seed)}"].to_numpy()
                    require(mask.sum() == expanded.sum() and mask[y].sum() == row.tp, "Random seed metrics mismatch")
                    individual_seed_masks.append(mask)
                require(np.array_equal(np.mean(individual_seed_masks, axis=0), data[f"{prefix}_random_mean"]),
                        "Random mean mask does not match its seeded runs")
    aggregate = pd.read_csv(root / "MATCHED_BUDGET_RESULTS.csv")
    keys = ["mode", "primary_rate", "extra_rate", "scenario", "policy"]
    totals = fold_rows.groupby(keys)[list(COUNT_FIELDS)].sum(min_count=1)
    require(len(totals) == len(aggregate) and not aggregate.duplicated(keys).any(),
            "Pooled result grid is incomplete or duplicated")
    for row in aggregate.itertuples():
        measured = totals.loc[tuple(getattr(row, key) for key in keys)]
        require(np.allclose(measured, [getattr(row, key) for key in COUNT_FIELDS], equal_nan=True),
                "Pooled metrics do not sum to fold counts")
    return {"score_folds": len(metadata), "fold_policy_rows_verified": mask_rows,
            "pooled_policy_rows_verified": len(aggregate)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root.resolve()
    try:
        print(json.dumps(verify(root), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Could not verify the local run. {exc}")


if __name__ == "__main__":
    main()
