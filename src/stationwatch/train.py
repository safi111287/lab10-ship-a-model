"""Fit estimators and score one partition at a time."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bike_data import FEATURES, TARGET


def fit_model(config, train, *, baseline=False):
    if baseline:
        estimator = DummyClassifier(strategy="most_frequent")
    elif config.model_type == "logistic":
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=config.logistic_c, max_iter=1000, random_state=config.seed
            ),
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=80,
            max_depth=config.forest_depth,
            random_state=config.seed,
            n_jobs=1,
        )
    return estimator.fit(train[FEATURES], train[TARGET])


def score(model, rows, threshold):
    y = rows[TARGET]
    positive_column = list(model.classes_).index(1)
    probability = model.predict_proba(rows[FEATURES])[:, positive_column]
    predicted = np.asarray(probability >= threshold, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
