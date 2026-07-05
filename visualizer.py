# ─────────────────────────────────────────────
#  visualizer.py  |  All charts & graphs
# ─────────────────────────────────────────────
"""
Eight visualisations available:

  1. Feature Importance Bar Chart
  2. Actual vs Predicted Scatter
  3. Residuals Distribution
  4. Delivery Time by Vehicle Type (box)
  5. Delivery Time by Order Type  (violin)
  6. Delivery Time vs Distance    (scatter + regression)
  7. Traffic & Weather Impact Heatmap
  8. ── Full Dashboard (all 8 plots in one figure) ──
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

from config import FEATURES, TARGET, TRAFFIC_IMPACT, WEATHER_IMPACT

# ── Shared style ───────────────────────────────
PALETTE    = "viridis"
BG_COLOR   = "#3E4305"
PANEL_BG   = "#1a1d27"
GRID_COLOR = "#2a2d3a"
TEXT_COLOR = "#bdbb16"
ACCENT     = "#9df74f"
ACCENT2    = "#f06292"
ACCENT3    = "#a5d6a7"

def _apply_dark_theme() -> None:
    plt.rcParams.update({
        "figure.facecolor":  BG_COLOR,
        "axes.facecolor":    PANEL_BG,
        "axes.edgecolor":    GRID_COLOR,
        "axes.labelcolor":   TEXT_COLOR,
        "xtick.color":       TEXT_COLOR,
        "ytick.color":       TEXT_COLOR,
        "text.color":        TEXT_COLOR,
        "grid.color":        GRID_COLOR,
        "grid.alpha":        0.4,
        "legend.facecolor":  PANEL_BG,
        "legend.edgecolor":  GRID_COLOR,
        "font.family":       "monospace",
    })


# ─────────────────────────────────────────────
#  1. Feature Importance
# ─────────────────────────────────────────────
def plot_feature_importance(model: GradientBoostingRegressor) -> None:
    """Horizontal bar chart of feature importances."""
    _apply_dark_theme()
    importances = model.feature_importances_
    labels = ["Distance (km)", "Driver Age", "Driver Rating", "Order Type", "Vehicle Type"]
    order  = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(
        [labels[i] for i in order],
        importances[order],
        color=[plt.cm.viridis(v) for v in importances[order] / importances.max()],
        edgecolor=GRID_COLOR, linewidth=0.6,
    )
    for bar, val in zip(bars, importances[order]):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9, color=TEXT_COLOR)

    ax.set_title("Feature Importance  |  Gradient Boosting", fontsize=13,
                 color=ACCENT, pad=14)
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", linestyle="--")
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  2. Actual vs Predicted
# ─────────────────────────────────────────────
def plot_actual_vs_predicted(
    model: GradientBoostingRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Scatter of actual vs predicted delivery times."""
    _apply_dark_theme()
    y_pred = model.predict(X_test)
    lims   = [min(y_test.min(), y_pred.min()) - 2,
              max(y_test.max(), y_pred.max()) + 2]

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, y_pred, alpha=0.35, s=18, color=ACCENT, edgecolors="none")
    ax.plot(lims, lims, color=ACCENT2, linewidth=1.5, linestyle="--", label="Perfect fit")

    from sklearn.metrics import r2_score, mean_absolute_error
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    ax.set_title(f"Actual vs Predicted Delivery Time\nR² = {r2:.4f}  |  MAE = {mae:.2f} min",
                 fontsize=12, color=ACCENT, pad=12)
    ax.set_xlabel("Actual (min)")
    ax.set_ylabel("Predicted (min)")
    ax.legend()
    ax.grid(linestyle="--")
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  3. Residuals Distribution
# ─────────────────────────────────────────────
def plot_residuals(
    model: GradientBoostingRegressor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Histogram + KDE of prediction residuals."""
    _apply_dark_theme()
    y_pred    = model.predict(X_test)
    residuals = y_test.values - y_pred

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(residuals, bins=50, color=ACCENT, alpha=0.6, edgecolor=BG_COLOR, density=True)
    sns.kdeplot(residuals, ax=ax, color=ACCENT2, linewidth=2)
    ax.axvline(0, color=ACCENT3, linewidth=1.5, linestyle="--", label="Zero error")

    ax.set_title("Residuals Distribution  (Actual − Predicted)", fontsize=12,
                 color=ACCENT, pad=12)
    ax.set_xlabel("Residual (min)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(linestyle="--")
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  4. Delivery Time by Vehicle Type
# ─────────────────────────────────────────────
def plot_time_by_vehicle(df: pd.DataFrame) -> None:
    """Box plot of delivery time per vehicle type."""
    _apply_dark_theme()
    order = df.groupby("Type_of_vehicle")[TARGET].median().sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette("viridis", len(order))
    sns.boxplot(data=df, x="Type_of_vehicle", y=TARGET, order=order,
                palette=palette, ax=ax, flierprops={"marker": ".", "alpha": 0.3})

    ax.set_title("Delivery Time by Vehicle Type", fontsize=12, color=ACCENT, pad=12)
    ax.set_xlabel("Vehicle Type")
    ax.set_ylabel("Time Taken (min)")
    ax.grid(axis="y", linestyle="--")
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  5. Delivery Time by Order Type
# ─────────────────────────────────────────────
def plot_time_by_order(df: pd.DataFrame) -> None:
    """Violin plot of delivery time per order type."""
    _apply_dark_theme()
    order = df.groupby("Type_of_order")[TARGET].median().sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette("magma", len(order))
    sns.violinplot(data=df, x="Type_of_order", y=TARGET, order=order,
                   palette=palette, ax=ax, inner="quartile")

    ax.set_title("Delivery Time by Order Type", fontsize=12, color=ACCENT, pad=12)
    ax.set_xlabel("Order Type")
    ax.set_ylabel("Time Taken (min)")
    ax.grid(axis="y", linestyle="--")
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  6. Delivery Time vs Distance
# ─────────────────────────────────────────────
def plot_time_vs_distance(df: pd.DataFrame) -> None:
    """Scatter with regression line: distance vs delivery time."""
    _apply_dark_theme()
    fig, ax = plt.subplots(figsize=(9, 5))

    sample = df.sample(min(2000, len(df)), random_state=42)
    ax.scatter(sample["Distance_km"], sample[TARGET],
               alpha=0.3, s=12, color=ACCENT, edgecolors="none")

    # Fit a simple polynomial trend line
    z  = np.polyfit(df["Distance_km"], df[TARGET], 2)
    p  = np.poly1d(z)
    xs = np.linspace(df["Distance_km"].min(), df["Distance_km"].max(), 200)
    ax.plot(xs, p(xs), color=ACCENT2, linewidth=2, label="Trend (poly-2)")

    ax.set_title("Delivery Time vs Distance", fontsize=12, color=ACCENT, pad=12)
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Time Taken (min)")
    ax.legend()
    ax.grid(linestyle="--")
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  7. Traffic & Weather Heatmap
# ─────────────────────────────────────────────
def plot_traffic_weather_heatmap() -> None:
    """
    Heatmap showing the combined time adjustment (min)
    for every traffic × weather combination.
    """
    _apply_dark_theme()
    traffic_keys = list(TRAFFIC_IMPACT.keys())
    weather_keys = list(WEATHER_IMPACT.keys())

    matrix = np.array([
        [TRAFFIC_IMPACT[t] + WEATHER_IMPACT[w]
         for w in weather_keys]
        for t in traffic_keys
    ])

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto")

    ax.set_xticks(range(len(weather_keys)));  ax.set_xticklabels(weather_keys)
    ax.set_yticks(range(len(traffic_keys)));  ax.set_yticklabels(traffic_keys)
    ax.set_xlabel("Weather Condition")
    ax.set_ylabel("Traffic Condition")
    ax.set_title("Combined Time Adjustment by Traffic & Weather (min)",
                 fontsize=12, color=ACCENT, pad=12)

    for r in range(len(traffic_keys)):
        for c in range(len(weather_keys)):
            val = matrix[r, c]
            ax.text(c, r, f"{val:+.1f}", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="white" if abs(val) > 4 else TEXT_COLOR)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Minutes added", color=TEXT_COLOR)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    fig.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
#  8. Full Dashboard  (all plots in one figure)
# ─────────────────────────────────────────────
def plot_dashboard(
    model:      GradientBoostingRegressor,
    df:         pd.DataFrame,
    X_test:     pd.DataFrame,
    y_test:     pd.Series,
) -> None:
    """Render all 7 charts in a single 4×2 dashboard figure."""
    _apply_dark_theme()
    from sklearn.metrics import r2_score, mean_absolute_error

    fig = plt.figure(figsize=(22, 18))
    fig.suptitle("Food Delivery Time — ML Dashboard",
                 fontsize=18, color=ACCENT, y=0.98, fontweight="bold")

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

    # ── (A) Feature importance ──────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    importances = model.feature_importances_
    labels = ["Distance", "Age", "Rating", "Order", "Vehicle"]
    order  = np.argsort(importances)
    colors = [plt.cm.viridis(v) for v in importances[order] / importances.max()]
    ax0.barh([labels[i] for i in order], importances[order],
             color=colors, edgecolor=GRID_COLOR, linewidth=0.5)
    ax0.set_title("Feature Importance", color=ACCENT, fontsize=10)
    ax0.grid(axis="x", linestyle="--")

    # ── (B) Actual vs Predicted ─────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    y_pred = model.predict(X_test)
    lims   = [min(y_test.min(), y_pred.min()) - 2,
              max(y_test.max(), y_pred.max()) + 2]
    ax1.scatter(y_test, y_pred, alpha=0.25, s=8, color=ACCENT, edgecolors="none")
    ax1.plot(lims, lims, color=ACCENT2, linewidth=1.5, linestyle="--")
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    ax1.set_title(f"Actual vs Predicted\nR²={r2:.3f}  MAE={mae:.1f}min",
                  color=ACCENT, fontsize=10)
    ax1.set_xlabel("Actual (min)", fontsize=8)
    ax1.set_ylabel("Predicted (min)", fontsize=8)
    ax1.grid(linestyle="--")

    # ── (C) Residuals ───────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    residuals = y_test.values - y_pred
    ax2.hist(residuals, bins=40, color=ACCENT, alpha=0.6,
             edgecolor=BG_COLOR, density=True)
    sns.kdeplot(residuals, ax=ax2, color=ACCENT2, linewidth=2)
    ax2.axvline(0, color=ACCENT3, linewidth=1.5, linestyle="--")
    ax2.set_title("Residuals Distribution", color=ACCENT, fontsize=10)
    ax2.set_xlabel("Residual (min)", fontsize=8)
    ax2.set_ylabel("Density", fontsize=8)
    ax2.grid(linestyle="--")

    # ── (D) Time by Vehicle ─────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    v_order = df.groupby("Type_of_vehicle")[TARGET].median().sort_values().index.tolist()
    sns.boxplot(data=df, x="Type_of_vehicle", y=TARGET, order=v_order,
                palette="viridis", ax=ax3,
                flierprops={"marker": ".", "markersize": 2, "alpha": 0.2})
    ax3.set_title("Time by Vehicle Type", color=ACCENT, fontsize=10)
    ax3.set_xlabel("Vehicle", fontsize=8)
    ax3.set_ylabel("Time (min)", fontsize=8)
    ax3.tick_params(axis="x", labelsize=7)
    ax3.grid(axis="y", linestyle="--")

    # ── (E) Time by Order ───────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    o_order = df.groupby("Type_of_order")[TARGET].median().sort_values().index.tolist()
    sns.violinplot(data=df, x="Type_of_order", y=TARGET, order=o_order,
                   palette="magma", ax=ax4, inner="quartile")
    ax4.set_title("Time by Order Type", color=ACCENT, fontsize=10)
    ax4.set_xlabel("Order Type", fontsize=8)
    ax4.set_ylabel("Time (min)", fontsize=8)
    ax4.grid(axis="y", linestyle="--")

    # ── (F) Time vs Distance ────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    sample = df.sample(min(1500, len(df)), random_state=42)
    ax5.scatter(sample["Distance_km"], sample[TARGET],
                alpha=0.25, s=8, color=ACCENT, edgecolors="none")
    z  = np.polyfit(df["Distance_km"], df[TARGET], 2)
    xs = np.linspace(df["Distance_km"].min(), df["Distance_km"].max(), 200)
    ax5.plot(xs, np.poly1d(z)(xs), color=ACCENT2, linewidth=2)
    ax5.set_title("Time vs Distance", color=ACCENT, fontsize=10)
    ax5.set_xlabel("Distance (km)", fontsize=8)
    ax5.set_ylabel("Time (min)", fontsize=8)
    ax5.grid(linestyle="--")

    # ── (G) Traffic & Weather Heatmap ──────────
    ax6 = fig.add_subplot(gs[2, :])
    traffic_keys = list(TRAFFIC_IMPACT.keys())
    weather_keys = list(WEATHER_IMPACT.keys())
    matrix = np.array([
        [TRAFFIC_IMPACT[t] + WEATHER_IMPACT[w] for w in weather_keys]
        for t in traffic_keys
    ])
    im = ax6.imshow(matrix, cmap="RdYlGn_r", aspect="auto")
    ax6.set_xticks(range(len(weather_keys))); ax6.set_xticklabels(weather_keys)
    ax6.set_yticks(range(len(traffic_keys))); ax6.set_yticklabels(traffic_keys)
    ax6.set_xlabel("Weather", fontsize=8)
    ax6.set_ylabel("Traffic", fontsize=8)
    ax6.set_title("Combined Time Adjustment — Traffic × Weather (min)",
                  color=ACCENT, fontsize=10)
    for r in range(len(traffic_keys)):
        for c in range(len(weather_keys)):
            val = matrix[r, c]
            ax6.text(c, r, f"{val:+.1f}", ha="center", va="center",
                     fontsize=11, fontweight="bold",
                     color="white" if abs(val) > 4 else TEXT_COLOR)
    fig.colorbar(im, ax=ax6, fraction=0.02, pad=0.01).set_label("Minutes", color=TEXT_COLOR)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("delivery_dashboard.png", dpi=150, bbox_inches="tight",
                facecolor=BG_COLOR)
    print("\n  Dashboard saved as  delivery_dashboard.png\n")
    plt.show()


# ─────────────────────────────────────────────
#  Graph menu
# ─────────────────────────────────────────────
GRAPH_MENU = {
    "1": ("Feature Importance",             lambda m, df, Xt, yt: plot_feature_importance(m)),
    "2": ("Actual vs Predicted",            lambda m, df, Xt, yt: plot_actual_vs_predicted(m, Xt, yt)),
    "3": ("Residuals Distribution",         lambda m, df, Xt, yt: plot_residuals(m, Xt, yt)),
    "4": ("Delivery Time by Vehicle Type",  lambda m, df, Xt, yt: plot_time_by_vehicle(df)),
    "5": ("Delivery Time by Order Type",    lambda m, df, Xt, yt: plot_time_by_order(df)),
    "6": ("Delivery Time vs Distance",      lambda m, df, Xt, yt: plot_time_vs_distance(df)),
    "7": ("Traffic & Weather Heatmap",      lambda m, df, Xt, yt: plot_traffic_weather_heatmap()),
    "8": ("Full Dashboard (all charts)",    lambda m, df, Xt, yt: plot_dashboard(m, df, Xt, yt)),
}


def show_graph_menu(model, df, X_test, y_test) -> None:
    """Interactive sub-menu for graph selection."""
    while True:
        print(f"\n  {'─'*45}")
        print("  VISUALISATIONS")
        print(f"  {'─'*45}")
        for key, (label, _) in GRAPH_MENU.items():
            print(f"    {key}.  {label}")
        print("    9.  Back to main menu")
        print(f"  {'─'*45}")

        choice = input("  Select graph (1–9): ").strip()
        if choice == "9":
            break
        if choice in GRAPH_MENU:
            _, fn = GRAPH_MENU[choice]
            fn(model, df, X_test, y_test)
            input("\n  Press Enter to return to graph menu...")
        else:
            print("  Invalid choice. Enter 1–9.")
