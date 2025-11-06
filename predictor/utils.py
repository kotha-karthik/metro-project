import os
import pandas as pd

DATA_PATH = os.path.join("predictor", "data", "hyderabad_metro.csv")

def load_metro_data():
    """Load the Hyderabad Metro dataset safely."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"✅ CSV Loaded Successfully! Shape: {df.shape}")
    return df
