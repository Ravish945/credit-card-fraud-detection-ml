"""
Preprocessing and Resampling Module for Credit Card Fraud Detection
"""
import joblib
from pathlib import Path
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler


class FraudDataPreprocessor:
    """Handles outlier-resistant feature scaling and stratified data partitioning."""

    def __init__(self, time_col: str = "Time", amount_col: str = "Amount", target_col: str = "Class"):
        self.time_col = time_col
        self.amount_col = amount_col
        self.target_col = target_col
        self.amount_scaler = RobustScaler()
        self.time_scaler = RobustScaler()
        self.feature_names = []

    def fit_transform_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.20,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Splits data before fitting scalers on train set to prevent data leakage.
        Applies RobustScaler to 'Amount' and 'Time'.
        """
        X = df.drop(columns=[self.target_col]).copy()
        y = df[self.target_col].copy()

        # Stratified train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        # Fit scalers only on training data
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()

        X_train_scaled[f"{self.amount_col}_scaled"] = self.amount_scaler.fit_transform(
            X_train[[self.amount_col]]
        )
        X_train_scaled[f"{self.time_col}_scaled"] = self.time_scaler.fit_transform(
            X_train[[self.time_col]]
        )

        X_test_scaled[f"{self.amount_col}_scaled"] = self.amount_scaler.transform(
            X_test[[self.amount_col]]
        )
        X_test_scaled[f"{self.time_col}_scaled"] = self.time_scaler.transform(
            X_test[[self.time_col]]
        )

        # Drop original unscaled columns
        X_train_scaled.drop(columns=[self.amount_col, self.time_col], inplace=True)
        X_test_scaled.drop(columns=[self.amount_col, self.time_col], inplace=True)

        self.feature_names = list(X_train_scaled.columns)

        return X_train_scaled, X_test_scaled, y_train, y_test

    def transform_single_transaction(self, sample_dict: Dict[str, Any]) -> pd.DataFrame:
        """Transforms a raw incoming transaction into the exact model feature space."""
        df_sample = pd.DataFrame([sample_dict])

        # Scale Amount and Time
        df_sample[f"{self.amount_col}_scaled"] = self.amount_scaler.transform(
            df_sample[[self.amount_col]]
        )
        df_sample[f"{self.time_col}_scaled"] = self.time_scaler.transform(
            df_sample[[self.time_col]]
        )
        df_sample.drop(columns=[self.amount_col, self.time_col], inplace=True)

        # Ensure correct column ordering
        return df_sample[self.feature_names]

    def save(self, filepath: str = "models/preprocessor.joblib"):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath: str = "models/preprocessor.joblib") -> "FraudDataPreprocessor":
        return joblib.load(filepath)


def apply_smote(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """Applies Synthetic Minority Over-sampling Technique (SMOTE)."""
    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res)


def apply_undersampling(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """Applies Random Under-Sampling to balance classes."""
    rus = RandomUnderSampler(random_state=random_state)
    X_res, y_res = rus.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res)
