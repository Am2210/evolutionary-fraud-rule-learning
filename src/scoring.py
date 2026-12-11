"""Score each fold and save local checkpoints before holdout evaluation."""
import json
from pathlib import Path

import numpy as np

from .data import TARGET, Fold, Preprocessor, sha256
from .models import primary_scores, residual_classifier


def ordered(scores, row_ids):
    if len(scores) != len(row_ids) or not np.isfinite(scores).all():
        raise ValueError("Scores and stable row IDs must align and scores must be finite")
    return np.lexsort((row_ids, -scores))


def rate_count(rate, n):
    if not 0 <= rate <= 1:
        raise ValueError("Review rate must be between zero and one")
    return int(round(rate * n))


def checkpoint_dir(out):
    return out / "results" / "private"


def prepare_partitions(data, fold):
    train, validation, test = [data.iloc[index] for index in fold.positions(data)]
    preprocessor = Preprocessor.fit(train, fold.train)
    return (*(preprocessor.transform(part) for part in (train, validation, test)),
            train, validation, test, preprocessor)


def lineage(cfg_path, dataset_path):
    return {
        "config_sha256": sha256(cfg_path),
        "dataset_sha256": sha256(dataset_path),
        "scoring_code_sha256": {name: sha256(Path(__file__).with_name(name))
                                for name in ("data.py", "models.py", "scoring.py")},
    }


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def score_path(out, fold_id):
    return checkpoint_dir(out) / f"corrected_fold{fold_id}_scores.npz"


def score_folds(data, out, cfg, mode_lineage):
    checkpoint_dir(out).mkdir(parents=True, exist_ok=True)
    for values in cfg["folds"]:
        fold = Fold.from_config(values)
        path = score_path(out, fold.id)
        meta_path = path.with_suffix(".json")
        if path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["lineage"] == mode_lineage and meta["scores_sha256"] == sha256(path):
                print(f"Reusing matching corrected fold {fold.id} score checkpoint", flush=True)
                continue
        print(f"Fitting corrected fold {fold.id} with training months {fold.train}", flush=True)
        X_train, X_val, X_test, train, val, test, preprocessor = prepare_partitions(data, fold)
        y_train, y_val = train[TARGET].to_numpy(), val[TARGET].to_numpy()
        val_score, test_score, duration = primary_scores(X_train, y_train, X_val, X_test, cfg["ebm"])
        residual = np.ones(len(val), dtype=bool)
        rank = ordered(val_score, val.index.to_numpy())
        residual[rank[:rate_count(cfg["primary_rate"], len(val))]] = False
        second_score, second_n, second_fraud, second_iterations = residual_classifier(
            X_train, X_val, y_val, X_test, residual)
        tmp_path = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_path, val_id=val.index.to_numpy(), test_id=test.index.to_numpy(),
                            val_score=val_score, test_score=test_score, second_score=second_score)
        tmp_path.replace(path)
        write_json(meta_path, {"lineage": mode_lineage, "scores_sha256": sha256(path), "fold": values,
                               "features": list(X_train), "training_levels": preprocessor.levels,
                               "fit_seconds": duration, "second_stage_development_rows": second_n,
                               "second_stage_development_fraud": second_fraud,
                               "second_stage_iterations": second_iterations})
        print(f"Saved corrected fold {fold.id} score checkpoint, EBM {duration:.1f}s", flush=True)
