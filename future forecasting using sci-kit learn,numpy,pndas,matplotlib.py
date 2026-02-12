import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet


def load_data(file_path):
    df = pd.read_excel(file_path)
    df["reservation_status_date"] = pd.to_datetime(
        df["reservation_status_date"],
        dayfirst=True,
        errors="coerce"
    )
    return df


def get_summary(df):
    summary = {
        "Total Bookings": len(df),
        "Total Revenue": df["total_payment"].sum(),
        "Avg ADR": round(df["adr"].mean(), 2),
        "Cancellations": df["canceled"].sum()
    }
    return summary


def forecast_revenue(df, periods=90):
    data = df.groupby("reservation_status_date")["total_payment"].sum().reset_index()
    data.columns = ["ds", "y"]
    model = Prophet()
    model.fit(data)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast, model


def forecast_cancellations(df, periods=90):
    data = df.groupby("reservation_status_date")["canceled"].sum().reset_index()
    data.columns = ["ds", "y"]
    model = Prophet()
    model.fit(data)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast, model


def forecast_occupancy(df, periods=90):
    df_clean = df.dropna(subset=["customer_ID", "reservation_status_date"])
    if df_clean.empty:
        print("No valid data for occupancy forecast.")
        return None, None
    data = df_clean.groupby("reservation_status_date")["customer_ID"].count().reset_index()
    data.columns = ["ds", "y"]
    model = Prophet()
    model.fit(data)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast, model


if __name__ == "__main__":

    file_path = r"C:\Users\70910\Downloads\final_hotel_bookings.xlsx"

    df = load_data(file_path)

    print("\n===== DATA SUMMARY =====")
    summary = get_summary(df)
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nGenerating Revenue Forecast...")
    revenue_forecast, revenue_model = forecast_revenue(df)

    plt.figure()
    plt.plot(revenue_forecast["ds"], revenue_forecast["yhat"])
    plt.title("Revenue Forecast")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.show()

    print("\nGenerating Cancellation Forecast...")
    cancellation_forecast, cancellation_model = forecast_cancellations(df)

    plt.figure()
    plt.plot(cancellation_forecast["ds"], cancellation_forecast["yhat"])
    plt.title("Cancellation Forecast")
    plt.xlabel("Date")
    plt.ylabel("Cancellations")
    plt.show()

    print("\nGenerating Occupancy Forecast...")
    occupancy_forecast, occupancy_model = forecast_occupancy(df)

    if occupancy_forecast is not None:
        plt.figure()
        plt.plot(occupancy_forecast["ds"], occupancy_forecast["yhat"])
        plt.title("Occupancy Forecast")
        plt.xlabel("Date")
        plt.ylabel("Occupancy")
        plt.show()

    print("\nAll forecasts completed successfully.")
