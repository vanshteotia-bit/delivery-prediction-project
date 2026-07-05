import ui
import model as mdl
import visualizer as viz
from data_loader import load_data


def main_menu(model, df, le_order, le_vehicle, X_test, y_test) -> None:
    """Main interactive loop."""
    while True:
        ui.clear()
        ui.banner()
        print("\n  What would you like to do?\n")
        print("    1.  Quick Prediction    (distance + basic details)")
        print("    2.  Detailed Prediction  (includes traffic & weather)")
        print("    3.  Batch Prediction    (multiple orders at once)")
        print("    4.  Sample Demo          (see example predictions)")
        print("    5.  ── Visualisations ── (graphs & charts)")
        print("    6.  Exit\n")

        choice = input("  Enter option (1–6): ").strip()

        if choice == "1":
            ui.quick_predict(model, le_order, le_vehicle)
            input("  Press Enter to return to menu...")

        elif choice == "2":
            ui.detailed_predict(model, le_order, le_vehicle)
            input("  Press Enter to return to menu...")

        elif choice == "3":
            ui.batch_predict(model, le_order, le_vehicle)
            input("  Press Enter to return to menu...")

        elif choice == "4":
            ui.sample_demo(model, le_order, le_vehicle)
            input("  Press Enter to return to menu...")

        elif choice == "5":
            viz.show_graph_menu(model, df, X_test, y_test)

        elif choice == "6":
            print("\n  Goodbye!\n")
            break

        else:
            print("  Invalid option — enter 1–6.")
            input("  Press Enter to try again...")


if __name__ == "__main__":
    ui.clear()
    ui.banner()
    print("\n  Initialising — please wait...\n")

    # Load & clean data
    df, le_order, le_vehicle = load_data()

    # Train model (also returns train/test splits for visualisations)
    model, X_train, y_train, X_test, y_test = mdl.train(df)

    # Launch interactive menu
    main_menu(model, df, le_order, le_vehicle, X_test, y_test)
