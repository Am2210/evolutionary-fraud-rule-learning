from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

TIME = "month"
TARGET = "fraud_bool"
AGE = "customer_age"
SENTINELS = {
    "prev_address_months_count": ("prev_addr_missing", "prev_addr_months_clean"),
    "bank_months_count": ("bank_months_missing", "bank_months_clean"),
    "current_address_months_count": ("curr_addr_missing", "curr_addr_months_clean"),
    "session_length_in_minutes": ("session_missing", "session_length_clean"),
    "credit_risk_score": ("credit_risk_score_missing", "credit_risk_score_clean"),
    "device_distinct_emails_8w": ("device_emails_8w_missing", "device_distinct_emails_8w_clean"),
}
CATEGORIES = ("payment_type", "employment_status", "housing_status", "device_os", "source")
BAF_COLUMNS = (
    "fraud_bool", "income", "name_email_similarity", "prev_address_months_count",
    "current_address_months_count", "customer_age", "days_since_request",
    "intended_balcon_amount", "payment_type", "zip_count_4w", "velocity_6h",
    "velocity_24h", "velocity_4w", "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w", "employment_status", "credit_risk_score",
    "email_is_free", "housing_status", "phone_home_valid", "phone_mobile_valid",
    "bank_months_count", "has_other_cards", "proposed_credit_limit", "foreign_request",
    "source", "session_length_in_minutes", "device_os", "keep_alive_session",
    "device_distinct_emails_8w", "device_fraud_count", "month",
)
FIXTURE_COLUMNS = ("month", "fraud_bool", "customer_age", "credit_risk_score", "device_os")
SCHEMAS = {"baf_variant_iv": BAF_COLUMNS, "synthetic_fixture": FIXTURE_COLUMNS}



@dataclass(frozen=True)
class Fold:
    id: int
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]

    @classmethod
    def from_config(cls, value):
        fold = cls(value["id"], *[tuple(value[k]) for k in ("train", "validation", "test")])
        for months in (fold.train, fold.validation, fold.test):
            if not months or tuple(sorted(set(months))) != months:
                raise ValueError("Each fold partition must contain sorted, unique months")
        if not (max(fold.train) < min(fold.validation) <= max(fold.validation) < min(fold.test)):
            raise ValueError("Training, validation and test must be ordered and disjoint")
        return fold

    def positions(self, data):
        parts = [np.flatnonzero(data[TIME].isin(months)) for months in
                 (self.train, self.validation, self.test)]
        for positions, months in zip(parts, (self.train, self.validation, self.test)):
            if set(data.iloc[positions][TIME].unique()) != set(months):
                raise ValueError(f"Fold {self.id} does not cover all declared months")
        return parts


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_data(path: Path, expected_hash: str, schema: str) -> pd.DataFrame:
    if schema not in SCHEMAS:
        raise ValueError(f"Unsupported dataset schema: {schema}")
    if not path.is_file():
        raise ValueError(f"Dataset file is missing: {path}. See data/README.md for acquisition and expected placement.")
    if sha256(path) != expected_hash:
        raise ValueError(
            f"Dataset SHA-256 does not match the recorded {schema} CSV. "
            "Check the archive, exact variant and file encoding in data/README.md."
        )
    df = pd.read_csv(path)
    if tuple(df.columns) != SCHEMAS[schema]:
        raise ValueError(f"Dataset columns do not match {schema} in the expected order")
    numeric = df.drop(columns=[c for c in CATEGORIES if c in df])
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in numeric.dtypes):
        raise ValueError(f"Non-numeric values found in a numeric {schema} feature")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Expected binary fraud_bool values (0 or 1)")
    months = df[TIME].to_numpy()
    if not np.isfinite(months).all() or (months < 0).any() or not np.equal(months, np.floor(months)).all():
        raise ValueError("Expected nonnegative integer month")
    if schema == "baf_variant_iv" and (df.shape != (1_000_000, 32) or set(months) != set(range(8))):
        raise ValueError("Expected 1,000,000 applications across Variant IV months 0–7")
    return df


def application_features(df):
    """Fixed rowwise transforms based on the documented feature semantics."""
    data = df.drop(columns=[TARGET, TIME, "device_fraud_count"], errors="ignore").copy()
    for col, (flag, clean) in SENTINELS.items():
        if col in data:
            data[flag] = data[col].eq(-1).astype("int8")
            data[clean] = data.pop(col).astype(float).mask(data[flag].astype(bool))
    if "proposed_credit_limit" in data:
        data["credit_limit_tier"] = pd.cut(data["proposed_credit_limit"],
            [-np.inf, 200, 1000, 1500, np.inf], labels=["low", "mid", "high", "very_high"]).astype(object)
    if "name_email_similarity" in data and "email_is_free" in data:
        data["email_identity_risk"] = (1 - data["name_email_similarity"]) * (1 - data["email_is_free"])
    if "credit_risk_score_clean" in data:
        data["credit_age_ratio"] = data["credit_risk_score_clean"] / (data[AGE] + 1)
    if "curr_addr_months_clean" in data and "prev_addr_months_clean" in data:
        data["address_stability_observed"] = data["curr_addr_months_clean"] / (data["prev_addr_months_clean"] + 1)
    return data


@dataclass(frozen=True)
class Preprocessor:
    train_months: tuple[int, ...]
    columns: tuple[str, ...]
    levels: dict[str, tuple[str, ...]]

    @classmethod
    def fit(cls, train: pd.DataFrame, expected_months):
        months = tuple(sorted(set(train[TIME])))
        if months != tuple(expected_months):
            raise ValueError("Preprocessing input does not match the fold's training scope")
        features = application_features(train)
        features = features.loc[:, features.nunique(dropna=False) > 1]
        levels = {}
        for name in features.select_dtypes(exclude="number"):
            values = features[name].value_counts(dropna=True)
            if "__OTHER__" in values:
                raise ValueError("Reserved category occurs in the raw data")
            levels[name] = tuple(sorted(str(value) for value in values[values >= 25].index))
        return cls(months, tuple(features.columns), levels)

    def transform(self, data):
        features = application_features(data).loc[:, list(self.columns)]
        for name, known in self.levels.items():
            values = features[name]
            features[name] = values.where(values.isin(known) | values.isna(), "__OTHER__")
        return features

    def rule_features(self, features):
        return features.drop(columns=["address_stability_observed", "source"], errors="ignore")


def age_groups(values):
    values = np.asarray(values, dtype=float)
    return np.where(np.isnan(values), "unknown", np.where(values > 50, ">50", "<=50"))
