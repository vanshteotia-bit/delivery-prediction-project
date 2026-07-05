# ─────────────────────────────────────────────
#  ui.py  |  CLI menus & input helpers
# ─────────────────────────────────────────────

import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
import pandas as pd

from config import (
    DIVIDER, THIN_LINE,
    ORDER_TYPES, VEHICLE_TYPES,
    TRAFFIC_IMPACT, WEATHER_IMPACT,
)
import model as mdl


# ── Utilities ──────────────────────────────────
def clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def banner() -> None:
    print(DIVIDER)
    print("        FOOD DELIVERY TIME PREDICTOR")
    print("        Powered by Gradient Boosting ML")
    print(DIVIDER)


def get_choice(prompt: str, options: list[str]) -> str:
    """Display a numbered menu and return the chosen value."""
    print(f"\n  {prompt}")
    for i, opt in enumerate(options, 1):
        print(f"    {i}. {opt}")
    while True:
        try:
            val = int(input("  Enter number: "))
            if 1 <= val <= len(options):
                return options[val - 1]
            print(f"  Please enter 1–{len(options)}.")
        except ValueError:
            print("  Invalid input — enter a number.")


def get_float(prompt: str, min_val: float, max_val: float) -> float:
    """Prompt for a float within [min_val, max_val]."""
    while True:
        try:
            val = float(input(f"  {prompt} ({min_val}–{max_val}): "))
            if min_val <= val <= max_val:
                return val
            print(f"  Enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("  Invalid input — enter a number.")


def get_int(prompt: str, min_val: int, max_val: int) -> int:
    """Prompt for an integer within [min_val, max_val]."""
    while True:
        try:
            val = int(input(f"  {prompt} ({min_val}–{max_val}): "))
            if min_val <= val <= max_val:
                return val
            print(f"  Enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("  Invalid input — enter a number.")


# ── Result display ─────────────────────────────
def show_result(
    pred: float,
    distance: float, age: int, rating: float,
    order_type: str, vehicle_type: str,
    traffic: str, weather: str,
) -> None:
    """Pretty-print a single prediction result."""
    low  = round(pred * 0.88)
    high = round(pred * 1.12)

    print(f"\n  {THIN_LINE}")
    print(f"  {'PREDICTION RESULT':^53}")
    print(f"  {THIN_LINE}")
    print(f"  Estimated delivery time  :  {round(pred)} minutes")
    print(f"  Likely range             :  {low} – {high} minutes")
    print(f"  {THIN_LINE}")
    print(f"  INPUTS USED")
    print(f"  {THIN_LINE}")
    print(f"  Distance                 :  {distance:.1f} km")
    print(f"  Delivery person age      :  {age}")
    print(f"  Delivery person rating   :  {rating}")
    print(f"  Order type               :  {order_type}")
    print(f"  Vehicle type             :  {vehicle_type}")
    print(f"  Traffic condition        :  {traffic}")
    print(f"  Weather condition        :  {weather}")
    print(f"  {THIN_LINE}")
    print(f"  FACTOR BREAKDOWN")
    print(f"  {THIN_LINE}")
    traffic_add = TRAFFIC_IMPACT[traffic]
    weather_add = WEATHER_IMPACT[weather]
    base        = pred - traffic_add - weather_add
    print(f"  Base model estimate      :  {round(base)} min")
    print(f"  Traffic adjustment       :  {'+' if traffic_add >= 0 else ''}{round(traffic_add)} min")
    print(f"  Weather adjustment       :  {'+' if weather_add >= 0 else ''}{round(weather_add)} min")
    print(f"  {THIN_LINE}")
    print(f"  FINAL ESTIMATE           :  {round(pred)} minutes")
    print(f"  {THIN_LINE}\n")


# ── Prediction modes ───────────────────────────
def quick_predict(
    model: GradientBoostingRegressor,
    le_order: LabelEncoder,
    le_vehicle: LabelEncoder,
) -> None:
    """Quick prediction — only essential inputs."""
    print(f"\n  {THIN_LINE}")
    print("  QUICK PREDICTION  (distance + key details)")
    print(f"  {THIN_LINE}")

    distance   = get_float("Distance in km", 0.1, 50.0)
    age        = get_int("Delivery person age", 15, 50)
    rating     = get_float("Delivery person rating", 1.0, 5.0)
    order_type = get_choice("Type of order", ORDER_TYPES)
    vehicle    = get_choice("Type of vehicle", VEHICLE_TYPES)

    pred = mdl.predict(model, le_order, le_vehicle,
                       distance, age, rating, order_type, vehicle)
    show_result(pred, distance, age, rating, order_type, vehicle, "none", "clear")


def detailed_predict(
    model: GradientBoostingRegressor,
    le_order: LabelEncoder,
    le_vehicle: LabelEncoder,
) -> None:
    """Detailed prediction — includes traffic & weather."""
    print(f"\n  {THIN_LINE}")
    print("  DETAILED PREDICTION  (includes traffic & weather)")
    print(f"  {THIN_LINE}")

    distance   = get_float("Distance in km", 0.1, 50.0)
    age        = get_int("Delivery person age", 15, 50)
    rating     = get_float("Delivery person rating", 1.0, 5.0)
    order_type = get_choice("Type of order", ORDER_TYPES)
    vehicle    = get_choice("Type of vehicle", VEHICLE_TYPES)
    traffic    = get_choice("Traffic condition", list(TRAFFIC_IMPACT.keys()))
    weather    = get_choice("Weather condition", list(WEATHER_IMPACT.keys()))

    pred = mdl.predict(model, le_order, le_vehicle,
                       distance, age, rating, order_type, vehicle, traffic, weather)
    show_result(pred, distance, age, rating, order_type, vehicle, traffic, weather)


def batch_predict(
    model: GradientBoostingRegressor,
    le_order: LabelEncoder,
    le_vehicle: LabelEncoder,
) -> None:
    """Predict for multiple orders at once."""
    print(f"\n  {THIN_LINE}")
    print("  BATCH PREDICTION")
    print(f"  {THIN_LINE}")

    try:
        n = int(input("  How many orders to predict? "))
        if n < 1:
            print("  Enter at least 1.")
            return
    except ValueError:
        print("  Invalid number.")
        return

    orders = []
    for i in range(1, n + 1):
        print(f"\n  --- Order {i} of {n} ---")
        distance   = get_float("Distance in km", 0.1, 50.0)
        age        = get_int("Delivery person age", 15, 50)
        rating     = get_float("Delivery person rating", 1.0, 5.0)
        order_type = get_choice("Type of order", ORDER_TYPES)
        vehicle    = get_choice("Type of vehicle", VEHICLE_TYPES)
        traffic    = get_choice("Traffic condition", list(TRAFFIC_IMPACT.keys()))
        weather    = get_choice("Weather condition", list(WEATHER_IMPACT.keys()))
        pred       = mdl.predict(model, le_order, le_vehicle,
                                 distance, age, rating, order_type,
                                 vehicle, traffic, weather)
        orders.append((i, distance, order_type, vehicle, traffic, weather, round(pred)))

    print(f"\n  {THIN_LINE}")
    print(f"  {'#':<4} {'Dist':>6} {'Order':<10} {'Vehicle':<18} "
          f"{'Traffic':<8} {'Weather':<8} {'ETA':>6}")
    print(f"  {THIN_LINE}")
    for row in orders:
        print(f"  {row[0]:<4} {row[1]:>5.1f}km {row[2]:<10} {row[3]:<18} "
              f"{row[4]:<8} {row[5]:<8} {row[6]:>4} min")
    print(f"  {THIN_LINE}\n")


def sample_demo(
    model: GradientBoostingRegressor,
    le_order: LabelEncoder,
    le_vehicle: LabelEncoder,
) -> None:
    """Show predictions for pre-set example cases."""
    examples = [
        (2.5,  28, 4.7, "Meal",   "motorcycle",       "low",    "clear"),
        (8.0,  35, 3.5, "Buffet", "scooter",           "high",   "rain"),
        (1.2,  22, 5.0, "Snack",  "electric_scooter",  "medium", "clear"),
        (12.0, 40, 4.0, "Drinks", "bicycle",            "jam",    "storm"),
        (5.5,  30, 4.2, "Meal",   "motorcycle",         "medium", "cloudy"),
    ]
    print(f"\n  {THIN_LINE}")
    print(f"  SAMPLE PREDICTIONS (pre-set examples)")
    print(f"  {THIN_LINE}")
    print(f"  {'Dist':>6} {'Order':<10} {'Vehicle':<18} {'Traffic':<8} {'Weather':<8} {'ETA':>6}")
    print(f"  {THIN_LINE}")
    for dist, age, rat, ord_, veh, traf, weat in examples:
        pred = mdl.predict(model, le_order, le_vehicle,
                           dist, age, rat, ord_, veh, traf, weat)
        print(f"  {dist:>5.1f}km {ord_:<10} {veh:<18} {traf:<8} {weat:<8} {round(pred):>4} min")
    print(f"  {THIN_LINE}\n")
