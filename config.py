# ─────────────────────────────────────────────
#  config.py  |  Constants & shared settings
# ─────────────────────────────────────────────

DATASET_PATH = "Food_Delivery_Time_Prediction_Case_Study.xlsx"

# Model features
FEATURES = [
    "Distance_km",
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Order_enc",
    "Vehicle_enc",
]
TARGET = "Time_taken(min)"

# Gradient Boosting hyper-parameters
MODEL_PARAMS = dict(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=4,
    random_state=42,
)

# Category options
ORDER_TYPES   = ["Snack", "Drinks", "Meal", "Buffet"]
VEHICLE_TYPES = ["motorcycle", "scooter", "electric_scooter", "bicycle"]

# Post-prediction adjustments (minutes)
TRAFFIC_IMPACT = {
    "none":   0.0,
    "low":   -2.5,
    "medium": 0.0,
    "high":   4.5,
    "jam":    9.0,
}
WEATHER_IMPACT = {
    "clear":   0.0,
    "cloudy":  0.5,
    "rain":    3.5,
    "fog":     2.0,
    "storm":   6.0,
}

# UI
DIVIDER   = "=" * 55
THIN_LINE = "-" * 55
