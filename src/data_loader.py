"""
Data Loader Module for Credit Card Fraud Detection
"""
from pathlib import Path
import pandas as pd


def load_credit_card_data(filepath: str = "data/creditcard.csv") -> pd.DataFrame:
    """Loads the Credit Card Fraud Detection dataset from a CSV file.

    Args:
        filepath: Path to the creditcard.csv file.

    Returns:
        pd.DataFrame containing the dataset.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. Please ensure the file exists."
        )

    df = pd.read_csv(filepath)
    # Ensure Class is integer
    df["Class"] = df["Class"].astype(int)
    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """Computes comprehensive summary statistics of the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        dict containing key metrics: total_records, total_features,
             fraud_count, legit_count, fraud_percentage, missing_values.
    """
    total_records = len(df)
    class_counts = df["Class"].value_counts().to_dict()
    fraud_count = class_counts.get(1, 0)
    legit_count = class_counts.get(0, 0)
    fraud_pct = (fraud_count / total_records) * 100.0 if total_records > 0 else 0.0

    return {
        "total_records": total_records,
        "total_features": df.shape[1],
        "legit_count": legit_count,
        "fraud_count": fraud_count,
        "fraud_percentage": fraud_pct,
        "missing_values": int(df.isnull().sum().sum()),
    }


if __name__ == "__main__":
    df = load_credit_card_data()
    summary = get_data_summary(df)
    print("Dataset Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
