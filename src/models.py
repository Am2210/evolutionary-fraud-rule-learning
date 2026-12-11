"""Primary scores and an independently encoded second-stage comparator."""
import time

from interpret.glassbox import ExplainableBoostingClassifier
from joblib import parallel_backend
from threadpoolctl import threadpool_limits
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def primary_scores(train, y_train, validation, test, options):
    start = time.perf_counter()
    model = ExplainableBoostingClassifier(**options)
    with parallel_backend("threading"), threadpool_limits(limits=1):
        model.fit(train, y_train)
        validation_scores = model.predict_proba(validation)[:, 1]
        test_scores = model.predict_proba(test)[:, 1]
    return validation_scores, test_scores, time.perf_counter() - start


def residual_classifier(train, validation, y_validation, test, residual_mask):
    """Train logistic coefficients on validation residuals and encoding on training only."""
    y = np.asarray(y_validation)[residual_mask]
    if np.unique(y).size < 2:
        raise ValueError("Residual classifier requires both labels in the development residual")
    numeric = list(train.select_dtypes(include="number"))
    category = list(train.select_dtypes(exclude="number"))
    encoder = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), category),
    ], sparse_threshold=1.0)
    with threadpool_limits(limits=1):
        encoder.fit(train)
        model = LogisticRegression(C=1, max_iter=500, random_state=131)
        model.fit(encoder.transform(validation.iloc[residual_mask]), y)
        score = model.predict_proba(encoder.transform(test))[:, 1]
    return score, int(y.size), int(y.sum()), int(model.n_iter_[0])
