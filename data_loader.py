# ─────────────────────────────────────────────
#  data_loader.py  |  Dataset loading & cleaning
# ─────────────────────────────────────────────

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import DATASET_PATH, FEATURES, TARGET


# ── Auto-install missing packages ─────────────
def _install(pkg: str) -> None:
    import subprocess
    for flags in [[], ["--break-system-packages"]]:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg, "-q"] + flags,
            capture_output=True,
        )
        if result.returncode == 0:
            return
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q", "--user"])


for _pkg in ["pandas", "numpy", "scikit-learn", "openpyxl", "matplotlib", "seaborn"]:
    try:
        __import__(_pkg.replace("-", "_").split(".")[0])
    except ImportError:
        print(f"Installing {_pkg}...")
        _install(_pkg)


# ── Haversine distance ─────────────────────────
def haversine(lat1: pd.Series, lon1: pd.Series,
              lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Vectorised great-circle distance in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ── File discovery ─────────────────────────────
def find_dataset():
    """Search common locations for the dataset."""
    candidates = [
        DATASET_PATH,
        os.path.join(os.path.dirname(__file__), DATASET_PATH),
        os.path.join(os.path.expanduser("~"), "Downloads", DATASET_PATH),
        os.path.join(os.path.expanduser("~"), "Desktop",   DATASET_PATH),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


# ── Main loader ────────────────────────────────
def load_data() -> tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
    """
    Load, clean, and feature-engineer the delivery dataset.

    Returns
    -------
    df         : cleaned DataFrame with encoded columns
    le_order   : fitted LabelEncoder for Type_of_order
    le_vehicle : fitted LabelEncoder for Type_of_vehicle
    """
    path = find_dataset()
    if path is None:
        print(f"\n  Dataset not found automatically (expected: {DATASET_PATH})")
        path = input("  Enter the full path to your .xlsx file: ").strip().strip('"\'')
        if not os.path.exists(path):
            sys.exit(f"\n  ERROR: File not found at '{path}'")

    print(f"\n  Loading dataset from: {path}")
    df = pd.read_excel(path)
    print(f"  Loaded {len(df):,} rows.")

    # ── Clean text columns
    df["Type_of_order"]   = df["Type_of_order"].str.strip()
    df["Type_of_vehicle"] = df["Type_of_vehicle"].str.strip()

    # ── Compute distance
    df["Distance_km"] = haversine(
        df["Restaurant_latitude"],        df["Restaurant_longitude"],
        df["Delivery_location_latitude"], df["Delivery_location_longitude"],
    )

    # ── Filter outliers / bad rows
    df = df[~((df["Restaurant_latitude"] == 0) & (df["Restaurant_longitude"] == 0))]
    df = df[(df["Delivery_person_Ratings"] >= 1.0) & (df["Delivery_person_Ratings"] <= 5.0)]
    df = df[df["Distance_km"] <= df["Distance_km"].quantile(0.99)].reset_index(drop=True)
    print(f"  After cleaning: {len(df):,} rows remain.")

    # ── Encode categories
    le_order   = LabelEncoder()
    le_vehicle = LabelEncoder()
    df["Order_enc"]   = le_order.fit_transform(df["Type_of_order"])
    df["Vehicle_enc"] = le_vehicle.fit_transform(df["Type_of_vehicle"])

    return df, le_order, le_vehicle
