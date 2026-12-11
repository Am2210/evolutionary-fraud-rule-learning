"""Run leakage-corrected exact-capacity evaluation on a verified CSV."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

try:
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from .data import AGE, TARGET, TIME, Fold, age_groups, load_data, sha256
    from .metrics import COUNT_FIELDS, augment, bounds, evaluate, mask_at, paired_bootstrap, rates
    from .rules import assert_scope, build_library, rule_hits, search
    from .scoring import (checkpoint_dir, lineage, ordered, prepare_partitions, rate_count,
                          score_folds, score_path, write_json)
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing dependency '{exc.name}'. Install with python -m pip install -r requirements.txt."
    ) from exc

MODE = "corrected"
KEYS = ("mode", "primary_rate", "extra_rate", "scenario", "policy")


def read_scores(out, expected_lineage, fold, val, test):
    data_path = score_path(out, fold.id)
    if not data_path.is_file() or not data_path.with_suffix(".json").is_file():
        raise ValueError(f"Missing score checkpoint for fold {fold.id}. Run --stage scores first.")
    meta = json.loads(data_path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta["lineage"] != expected_lineage or meta["scores_sha256"] != sha256(data_path):
        raise ValueError("A score checkpoint failed lineage checks. Rerun scoring.")
    with np.load(data_path, allow_pickle=False) as handle:
        scores = dict(handle)
    if not (np.array_equal(scores["val_id"], val.index) and np.array_equal(scores["test_id"], test.index)):
        raise ValueError("Score checkpoints do not align with the current fold rows")
    return scores, meta


def rule_size(rules):
    return len(rules), sum(len(rule.conditions) for rule in rules)


def random_priority(rank, seed):
    return np.random.default_rng(seed).permutation(rank)


def plan_scenarios(cfg, fold, scores, meta, X, raw, out):
    X_train, X_val, X_test, proc = X
    train, val, test = raw
    if TARGET in test:
        raise ValueError("Test outcomes must be withheld from policy construction")
    n_val, n_test = len(val), len(test)
    primary_rate = cfg["primary_rate"]
    val_rank = ordered(scores["val_score"], scores["val_id"])
    test_rank = ordered(scores["test_score"], scores["test_id"])
    stage2_rank = ordered(scores["second_score"], scores["test_id"])
    val_k = rate_count(primary_rate, n_val)
    primary = mask_at(test_rank, rate_count(primary_rate, n_test))
    X_train, X_val, X_test = [proc.rule_features(frame) for frame in (X_train, X_val, X_test)]

    ga_options = {key: value for key, value in cfg["ga"].items() if key != "max_rules"}
    library = build_library(X_train, train[TARGET].to_numpy(),
                            max_rules=cfg["ga"]["max_rules"], scope=fold.train,
                            observed_months=train[TIME].to_numpy())
    assert_scope(library, fold.train)
    n_primary = int(primary.sum())
    frozen = {"mode": MODE, "fold": fold.id, "primary_rate": primary_rate,
              "training_months": list(fold.train), "validation_months": list(fold.validation),
              "test_months": list(fold.test), "scoring_lineage": meta["lineage"],
              "validation_primary_k": val_k, "library": library.as_dict(), "operating_points": []}
    scenarios = []
    for extra_rate in cfg["extra_rates"]:
        val_extra_k = rate_count(extra_rate, n_val)
        size_k = rate_count(extra_rate, n_test)
        choice = search(library, X_val, val[TARGET].to_numpy(), val_rank, val_k, val_extra_k,
                        valid_months=fold.validation, observed_months=val[TIME].to_numpy(), **ga_options)
        candidates = {"simple": choice.simple, "greedy": choice.greedy, "evolutionary": choice.evolved}
        candidates.update({f"evolutionary_max{k}": v for k, v in choice.by_size.items()
                           if k < cfg["ga"]["max_size"]})
        hits_by_policy = {name: rule_hits(X_test, rules) for name, rules in candidates.items()}
        scenario, extra_k = "fixed_extra", size_k
        chosen = {"extra_rate": extra_rate, "validation_extra_k": val_extra_k,
                  "train_validation_selection": choice.as_dict(),
                  "extra_k_by_scenario": {scenario: extra_k}, "test_mask_sha256": {}}
        frozen["operating_points"].append(chosen)
        masks = {"primary_ebm": (primary, np.nan, np.nan, np.nan, np.nan)}
        expanded, _ = augment(primary, test_rank, extra_k)
        masks["expanded_ebm"] = (expanded, np.nan, np.nan, np.nan, np.nan)
        secondary, _ = augment(primary, stage2_rank, extra_k)
        masks["second_stage"] = (secondary, np.nan, np.nan, np.nan, np.nan)
        for name, rules in candidates.items():
            mask, n_hits = augment(primary, test_rank, extra_k, hits_by_policy[name])
            masks[name] = (mask, n_hits, extra_k - n_hits, *rule_size(rules))
        random_masks = {seed: augment(primary, random_priority(test_rank, seed), extra_k)[0]
                        for seed in cfg["random_seeds"]}
        for name, (mask, *_) in masks.items():
            expected = n_primary if name == "primary_ebm" else n_primary + extra_k
            if int(mask.sum()) != expected or not np.all(mask[primary]):
                raise ValueError(f"Incorrect capacity or primary queue for {name}")
        if any(int(mask.sum()) != n_primary + extra_k for mask in random_masks.values()):
            raise ValueError("Random residual comparator has incorrect capacity")
        masks["random_mean"] = (np.mean(list(random_masks.values()), axis=0),
                                np.nan, np.nan, np.nan, np.nan)
        chosen["test_mask_sha256"][scenario] = {
            name: hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()
            for name, mask in {**{name: v[0] for name, v in masks.items()},
                               **{f"random_{seed}": mask for seed, mask in random_masks.items()}}.items()
        }
        scenarios.append((extra_rate, scenario, masks, random_masks))
    # Typed rules, priority, capacity and every test mask are frozen before outcome scoring.
    # The caller reads test outcomes only after this function returns.
    freeze_path = checkpoint_dir(out) / f"{MODE}_fold{fold.id}_frozen.json"
    write_json(freeze_path, frozen)
    return scenarios, freeze_path


def interval(y, mask, expanded, cfg, key):
    digest = hashlib.sha256(f"{cfg['bootstrap_seed']}|{key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return paired_bootstrap(y, mask, expanded, rng, cfg["bootstrap_repetitions"])


def score_scenarios(fold, cfg, test, scores, scenarios):
    y = test[TARGET].to_numpy(dtype=bool)
    ages = age_groups(test[AGE].to_numpy())
    empirical_ages = np.where(test[AGE].isna(), "unknown",
                              np.where(test[AGE] >= 50, ">=50", "<50"))
    predictions = dict(row_id=scores["test_id"], month=test[TIME].to_numpy(),
                       fraud_bool=y, age_group=ages, ebm_score=scores["test_score"],
                       second_stage_score=scores["second_score"])
    fold_rows, subgroup_rows, sensitivity, seed_rows, intervals = [], [], [], [], {}
    for extra_rate, scenario, masks, random_masks in scenarios:
        primary = masks["primary_ebm"][0]
        expanded = masks["expanded_ebm"][0]
        key_fields = dict(mode=MODE, fold=fold.id, test_month=int(fold.test[0]),
                          primary_rate=cfg["primary_rate"], extra_rate=extra_rate, scenario=scenario)
        prefix = f"{scenario}_{round(extra_rate * 10000):04d}bp"
        for policy, (mask, n_hits, fallback, n_rules, n_conditions) in masks.items():
            info = dict(key_fields, policy=policy, n_rules=n_rules, n_conditions=n_conditions)
            values = evaluate(y, mask, primary, expanded, n_hits, fallback)
            row = dict(info, **values)
            if policy != "primary_ebm":
                group = tuple(info[k] for k in KEYS)
                draws = interval(y, mask, expanded, cfg, (group[:-1], fold.id))
                intervals[group] = draws
                row.update(bounds(draws))
            fold_rows.append(row)
            predictions[f"{prefix}_{policy}"] = mask
            for groups, output in ((ages, subgroup_rows), (empirical_ages, sensitivity)):
                for age in sorted(set(groups)):
                    keep = groups == age
                    stats = evaluate(y[keep], mask[keep], primary[keep], expanded[keep])
                    output.append(dict(info, age_group=age, **stats))
        for seed, mask in random_masks.items():
            seed_rows.append(dict(key_fields, policy="random", run_seed=seed,
                                  **evaluate(y, mask, primary, expanded)))
            predictions[f"{prefix}_random_{seed}"] = mask
    return fold_rows, subgroup_rows, sensitivity, seed_rows, intervals, predictions


def pool(rows, keys, intervals=None):
    records = []
    for key, frame in pd.DataFrame(rows).groupby(list(keys), sort=False, dropna=False):
        values = {field: frame[field].sum(min_count=1) for field in COUNT_FIELDS}
        row = dict(zip(keys, key), n_folds=frame["fold"].nunique(), aggregation="pooled", **rates(values))
        for name in ("n_rules", "n_conditions"):
            if name in frame:
                row[name] = frame[name].mean()
        if intervals is not None and key in intervals:
            row.update(bounds(np.sum(intervals[key], axis=0)))
        records.append(row)
    return pd.DataFrame(records)


def evaluate_folds(data, out, cfg, expected_lineage):
    start = time.perf_counter()
    fold_rows, subgroup_rows, age_sensitivity, seed_rows, sources = [], [], [], [], []
    all_intervals = defaultdict(list)
    for value in cfg["folds"]:
        fold = Fold.from_config(value)
        print(f"Evaluating corrected fold {fold.id}", flush=True)
        X_train, X_val, X_test, train, val, test, proc = prepare_partitions(data, fold)
        scores, meta = read_scores(out, expected_lineage, fold, val, test)
        plans, freeze_path = plan_scenarios(cfg, fold, scores, meta,
                                          (X_train, X_val, X_test, proc), (train, val, test[[TIME, AGE]]), out)
        rows, subgroups, sensitivity, seeds, intervals, predictions = score_scenarios(fold, cfg, test, scores, plans)
        fold_rows.extend(rows)
        subgroup_rows.extend(subgroups)
        age_sensitivity.extend(sensitivity)
        seed_rows.extend(seeds)
        for key, draws in intervals.items():
            all_intervals[key].append(draws)
        private = checkpoint_dir(out) / f"{MODE}_fold{fold.id}_alerts.parquet"
        pd.DataFrame(predictions).to_parquet(private, index=False)
        sources.append(dict(mode=MODE, **meta,
                            frozen_file=freeze_path.relative_to(out).as_posix(),
                            frozen_sha256=sha256(freeze_path),
                            row_alert_file=private.relative_to(out).as_posix(), row_alert_sha256=sha256(private)))
        del X_train, X_val, X_test, train, val, test, predictions, plans
    aggregate = pool(fold_rows, KEYS, all_intervals)
    pd.DataFrame(fold_rows).to_csv(out / "FOLD_LEVEL_RESULTS.csv", index=False)
    aggregate.to_csv(out / "MATCHED_BUDGET_RESULTS.csv", index=False)
    path = out / "results"
    for groups, filename in ((subgroup_rows, "subgroup_results.csv"),
                             (age_sensitivity, "subgroup_age_boundary_sensitivity.csv")):
        grouped = pool(groups, (*KEYS, "age_group"))
        pd.concat([pd.DataFrame(groups), grouped], ignore_index=True).to_csv(path / filename, index=False)
    seed_frame = pd.DataFrame(seed_rows)
    seed_pool = pool(seed_rows, (*KEYS, "run_seed"))
    pd.concat([seed_frame, seed_pool], ignore_index=True).to_csv(path / "random_seed_results.csv", index=False)
    with pd.option_context("display.max_rows", None):
        print(aggregate.loc[aggregate["scenario"] == "fixed_extra",
                  ["mode", "extra_rate", "policy", "total_reviews", "tp", "delta_tp_vs_expanded",
                   "delta_tp_ci_low", "delta_tp_ci_high"]].to_string(index=False), flush=True)
    write_json(out / "RUN_MANIFEST.json", {
        "status": "predictions_and_metrics_complete", "run": cfg,
        "completed_utc": datetime.now(timezone.utc).isoformat(), "evaluation_seconds": time.perf_counter() - start,
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": {name: version(name) for name in (
            "numpy", "pandas", "pyarrow", "interpret-core", "scikit-learn", "scipy", "matplotlib",
            "joblib", "threadpoolctl")},
        "workflow": ["python -B -m src.run --config <config> --output-dir <run directory>",
                     "python -B -m src.verify --root <run directory>"],
        "code_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "score_and_freeze_lineage": sources,
        "metric_sha256": {p.relative_to(out).as_posix(): sha256(p) for p in [
            out / "FOLD_LEVEL_RESULTS.csv", out / "MATCHED_BUDGET_RESULTS.csv", *sorted(path.glob("*.csv"))]},
        "uncertainty": "95% paired fixed-policy application bootstrap, pooled by summing fold draws",
        "row_data_policy": "Confined to results/private. Exclude scores, label-level alert files and rule freezes from public release pending rights review.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, help="Override the configured CSV location")
    parser.add_argument("--output-dir", type=Path, help="Write into runs/ or a directory outside this repository")
    parser.add_argument("--stage", choices=("all", "scores", "evaluate"), default="all")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        cfg_path = args.config.resolve()
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        folds = [Fold.from_config(value) for value in cfg["folds"]]
        test_months = [month for fold in folds for month in fold.test]
        if not folds or len({fold.id for fold in folds}) != len(folds) or len(set(test_months)) != len(test_months):
            raise ValueError("Specify folds with unique identifiers and nonoverlapping test months.")
        if any(len(fold.test) != 1 for fold in folds):
            raise ValueError("The protocol expects one test month per fold.")
        if len(set(cfg["random_seeds"])) != len(cfg["random_seeds"]) or not cfg["random_seeds"]:
            raise ValueError("Configure distinct seeds and at least one random replicate.")
        parsed_rates = cfg["extra_rates"]
        if not parsed_rates or len({round(rate * 10000) for rate in parsed_rates}) != len(parsed_rates):
            raise ValueError("Specify additional review rates that resolve to distinct basis points.")
        if not 0 < cfg["primary_rate"] < 1 or any(
                rate <= 0 or cfg["primary_rate"] + rate > 1 for rate in parsed_rates):
            raise ValueError("Require a positive first-tier and additional tier within total capacity.")
        configured_root = (root / "runs").resolve()
        out = (args.output_dir or configured_root / cfg["name"]).resolve()
        if out.is_relative_to(root) and (out == configured_root or not out.is_relative_to(configured_root)):
            raise ValueError("Choose a named output directory under runs/ or outside this repository.")
        dataset = (args.dataset or root / cfg["dataset"]).resolve()
        data = load_data(dataset, cfg["verify_dataset_sha256"], cfg["dataset_schema"])
        input_lineage = lineage(cfg_path, dataset)
        if args.stage in {"all", "scores"}:
            score_folds(data, out, cfg, input_lineage)
        if args.stage in {"all", "evaluate"}:
            with threadpool_limits(limits=1):
                evaluate_folds(data, out, cfg, input_lineage)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
