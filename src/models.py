"""
Machine Learning Models Factory for Credit Card Fraud Detection
"""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from typing import Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest,
    HistGradientBoostingClassifier
)

# Attempt to load XGBoost; fallback to HistGradientBoostingClassifier if libomp missing
HAS_XGBOOST = False
try:
    from xgboost import XGBClassifier
    # Verify dynamic library loading
    _test = XGBClassifier()
    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


def get_models(scale_pos_weight: float = 578.0, random_state: int = 42) -> Dict[str, Any]:
    """Returns a dictionary of competitive classifiers configured for fraud detection."""
    models = {
        "Logistic Regression (Baseline)": LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state
        ),
        "Logistic Regression (Balanced)": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=random_state
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1
        )
    }

    if HAS_XGBOOST:
        models["XGBoost (Cost-Sensitive)"] = XGBClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.08,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        # High performance gradient boosted trees natively supported in scikit-learn
        models["Gradient Boosting (Hist / Cost-Sensitive)"] = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=5,
            learning_rate=0.08,
            class_weight="balanced",
            random_state=random_state
        )

    models["Isolation Forest (Anomaly Detection)"] = IsolationForest(
        contamination=0.00173,
        n_estimators=100,
        random_state=random_state,
        n_jobs=-1
    )

    return models

