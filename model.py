# ─────────────────────────────────────────────
#  model.py  |  Training & prediction
# ─────────────────────────────────────────────

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

from config import FEATURES, TARGET, MODEL_PARAMS, TRAFFIC_IMPACT, WEATHER_IMPACT


def train(df: pd.DataFrame) -> tuple[GradientBoostingRegressor,
                                     pd.DataFrame, pd.Series,
                                     pd.DataFrame, pd.Series]:
    """
    Train the Gradient Boosting model.

    Returns
    -------
    model                     : fitted estimator
    X_train, y_train          : training split
    X_test,  y_test           : held-out test split
    """
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("  Training Gradient Boosting model...")
    model = GradientBoostingRegressor(**MODEL_PARAMS)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)
    print(f"  Model ready!  MAE = {mae:.2f} min  |  R² = {r2:.4f}\n")

    return model, X_train, y_train, X_test, y_test


def predict(
    model:      GradientBoostingRegressor,
    le_order:   LabelEncoder,
    le_vehicle: LabelEncoder,
    distance:   float,
    age:        int,
    rating:     float,
    order_type: str,
    vehicle_type: str,
    traffic:    str = "none",
    weather:    str = "clear",
) -> float:
    """Return adjusted predicted delivery time in minutes (minimum 5 min)."""
    order_enc   = le_order.transform([order_type])[0]
    vehicle_enc = le_vehicle.transform([vehicle_type])[0]

    X_input = pd.DataFrame(
        [[distance, age, rating, order_enc, vehicle_enc]],
        columns=FEATURES,
    )
    base   = model.predict(X_input)[0]
    adj    = base + TRAFFIC_IMPACT[traffic] + WEATHER_IMPACT[weather]
    return max(5.0, adj)
