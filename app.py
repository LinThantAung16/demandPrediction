import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import joblib

# Configure Streamlit page settings
st.set_page_config(page_title="Inventory & Demand Dashboard", layout="wide")

#File path from this folder
DEFAULT_SALES_PATH = "sales_data.csv"
DEFAULT_LEAD_TIME_PATH = "lead_time_median.csv"

# Load trained model and supporting files
model = joblib.load("mlp_model.pkl")
le_store = joblib.load("store_encoder.pkl")
le_product = joblib.load("product_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")


SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]

######START HELPER FUNCTION#########

#Clean White Spaces
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

def prepare_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    df = df.copy()
     # Convert Date column to datetime; invalid values become NaT
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
   

    numeric_cols = [
        "Inventory Level", "Units Sold", "Demand", "Units Ordered", "Price",
        "Discount", "Competitor Pricing", "Lead Time",
        "Promotion", "Epidemic"
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

   
     # If Promotion is missing, default to 0
    df["Promotion"] = pd.to_numeric(df.get("Promotion", 0), errors="coerce").fillna(0)

    # Remove rows missing important core data
    df = df.dropna(subset=["Date", "Store ID", "Product ID", "Inventory Level", "Units Sold", "Demand", "Seasonality"])

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month Name"] = df["Date"].dt.month_name()
    df["Weekday"] = df["Date"].dt.day_name()

    df = df.sort_values(["Store ID", "Product ID", "Date"]).reset_index(drop=True)
    return df



#Helper for CRUD 
def save_data(df: pd.DataFrame) -> None:
    df = df.copy().sort_values(["Store ID", "Product ID", "Date"]).reset_index(drop=True)
    df.to_csv(DEFAULT_SALES_PATH, index=False)

    
def get_store_product_history(df: pd.DataFrame, store_id: str, product_id: str) -> pd.DataFrame:
    return df[
        (df["Store ID"] == store_id) &
        (df["Product ID"] == product_id)
    ].sort_values("Date").copy()

#Validation
def safe_float(value, default=0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def sort_seasons(values) -> list[str]:
    unique_vals = list(pd.Series(values).dropna().astype(str).unique())
    ordered = [s for s in SEASON_ORDER if s in unique_vals]
    leftovers = sorted([s for s in unique_vals if s not in ordered])
    return ordered + leftovers

#For products sale over time
def filter_by_time_range(df: pd.DataFrame, time_range: str) -> pd.DataFrame:
    max_date = df["Date"].max()

    if time_range == "Past 7 Days":
        start_date = max_date - pd.Timedelta(days=6)
        return df[df["Date"] >= start_date]
    if time_range == "Past 30 Days":
        start_date = max_date - pd.Timedelta(days=29)
        return df[df["Date"] >= start_date]
    if time_range == "Past 12 Months":
        start_date = max_date - pd.DateOffset(months=12)
        return df[df["Date"] >= start_date]

    return df




# ---------- dashboard helpers  ----------
def dashboard_apply_filters(df: pd.DataFrame):
    st.sidebar.markdown("---")
    st.sidebar.subheader("Dashboard Filters")

    stores = sorted(df["Store ID"].dropna().unique().tolist())
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    selected_dates = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="dashboard_date_range"
    )

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date, end_date = min_date, max_date

    selected_store = st.sidebar.selectbox("Store ID", stores, key="dashboard_store")


    filtered = df[
        (df["Date"].dt.date >= start_date) &
        (df["Date"].dt.date <= end_date) &
        (df["Store ID"] == selected_store)
    ].copy()

 
    product_options = sorted(filtered["Product ID"].dropna().unique().tolist())
    selected_product = st.sidebar.selectbox(
        "Product drill-down",
        options=["All Products"] + product_options,
        key="dashboard_product_drill"
    )

    return filtered, selected_product, selected_store, start_date, end_date


#dashboard's inventory main data   
def build_inventory(filtered_df: pd.DataFrame, lead_df: pd.DataFrame):
    if filtered_df.empty:
        return pd.DataFrame(), pd.NaT

    enriched = filtered_df.merge(
        lead_df[["Store ID", "Product ID", "Lead Time"]],
        on=["Store ID", "Product ID"],
        how="left",
        suffixes=("", "_lead")
    )
    enriched["Lead Time"] = pd.to_numeric(enriched.get("Lead Time", 1), errors="coerce").fillna(1).clip(lower=1)

    latest_date = enriched["Date"].max()

    # Aggregate history into one latest summary row
    grouped = (
        enriched.groupby(["Store ID", "Product ID"])
        .agg(
            Category=("Category", "last"),
            Region=("Region", "last"),
            Current_Inventory=("Inventory Level", "last"),
            Latest_Units_Sold=("Units Sold", "last"),
            Latest_Units_Ordered=("Units Ordered", "last"),
            Price=("Price", "last"),
            Discount=("Discount", "last"),
            Promotion=("Promotion", "last"),
            Competitor_Pricing=("Competitor Pricing", "last"),
            Weather_Condition=("Weather Condition", "last"),
            Seasonality=("Seasonality", "last"),
            Epidemic=("Epidemic", "last"),
            Lead_Time=("Lead Time", "last"),
            Avg_Daily_Demand=("Demand", "mean"),
            Median_Daily_Demand=("Demand", "median"),
            Max_Daily_Demand=("Demand", "max"),
            Std_Demand=("Demand", "std"),
            Total_Historical_Demand=("Demand", "sum")
        )
        .reset_index()
    )

   
    # Inventory planning formulas
    grouped["Std_Demand"] = grouped["Std_Demand"].fillna(0)
    grouped["Safety_Stock"] = grouped["Std_Demand"] * np.sqrt(grouped["Lead_Time"])
    grouped["Reorder_Point"] = ( (grouped["Avg_Daily_Demand"] * grouped["Lead_Time"]) + grouped["Safety_Stock"]).round(2)


    grouped["Suggested_Order_Qty"] = (grouped["Reorder_Point"] - grouped["Current_Inventory"]).clip(lower=0).round(2)

    #Calculate how many days to cover
    grouped["Days_of_Cover"] = np.where(
       grouped["Avg_Daily_Demand"] > 0,
    (grouped["Current_Inventory"] / grouped["Avg_Daily_Demand"]).round().astype(int),
    0
    )
    
    #Determine stock status
    conditions = [
        grouped["Current_Inventory"] <= grouped["Reorder_Point"],
        grouped["Current_Inventory"] >= grouped["Reorder_Point"] * 1.25
    ]
    choices = ["Low Stock", "Overstock"]
    grouped["Stock_Status"] = np.select(conditions, choices, default="Normal")

    grouped["Manager_Action"] = np.select(
        [
            grouped["Stock_Status"] == "Low Stock",
            grouped["Stock_Status"] == "Overstock"
        ],
        [
            "Reorder now",
            "Overstock / consider promotion"
        ],
        default="Monitor"
    )
   

    ordered_cols = [
        "Store ID", "Product ID", "Category", "Region", "Current_Inventory",
        "Avg_Daily_Demand", "Lead_Time",
        "Safety_Stock", "Reorder_Point", 
        "Suggested_Order_Qty", "Days_of_Cover", "Stock_Status",
        "Manager_Action",  "Price", "Discount", "Promotion",
        "Competitor_Pricing", "Seasonality", "Weather_Condition", "Epidemic"
    ]

    return grouped[ordered_cols].sort_values(
        by=["Stock_Status", "Suggested_Order_Qty", "Avg_Daily_Demand"],
        ascending=[True, False, False]
    ), latest_date


#show kpi 
def render_dashboard_kpis(snapshot: pd.DataFrame):
    total_inventory = int(snapshot["Current_Inventory"].sum())
    low_stock_count = int((snapshot["Stock_Status"] == "Low Stock").sum())
    overstock_count = int((snapshot["Stock_Status"] == "Overstock").sum())
   
    #c = column
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Inventory ", f"{total_inventory:,}")
    c2.metric("Low Stock Items", f"{low_stock_count:,}")
    c3.metric("Overstocked Items", f"{overstock_count:,}")


def render_dashboard_inventory_status(snapshot: pd.DataFrame):
    st.subheader("Inventory Status")
    display_cols = [
       "Product ID", "Current_Inventory",
        "Avg_Daily_Demand", "Lead_Time", "Reorder_Point", 
        "Suggested_Order_Qty", "Days_of_Cover", "Stock_Status"
    ]
    display_df = snapshot[display_cols].copy()
    display_df["Avg_Daily_Demand"] = display_df["Avg_Daily_Demand"].round(2)
    display_df["Days_of_Cover"] = display_df["Days_of_Cover"].round(2)
    
    st.dataframe(display_df, use_container_width=True, height=420)


def render_dashboard_alerts(snapshot: pd.DataFrame):
    st.subheader("Alerts and Recommendations")
    low_stock = snapshot[snapshot["Stock_Status"] == "Low Stock"].copy()
    overstock = snapshot[snapshot["Stock_Status"] == "Overstock"].copy()

    alert1, alert2 = st.columns(2)

    with alert1:
        st.markdown("**Low Stock Alerts**")
        if low_stock.empty:
            st.success("No low stock alerts in the current filter view.")
        else:
            low_stock_view = low_stock[
                [
                    "Store ID", "Product ID", "Category", "Current_Inventory",
                    "Avg_Daily_Demand", "Lead_Time", "Reorder_Point",
                    "Suggested_Order_Qty", "Manager_Action"
                ]
            ].copy()
            low_stock_view["Avg_Daily_Demand"] = low_stock_view["Avg_Daily_Demand"].round(2)
            st.dataframe(low_stock_view, use_container_width=True, height=300)

    with alert2:
        st.markdown("**Overstock Alerts**")
        if overstock.empty:
            st.success("No overstock alerts in the current filter view.")
        else:
            overstock_view = overstock[
                [
                    "Store ID", "Product ID", "Category", "Current_Inventory",
                    "Reorder_Point", "Days_of_Cover", "Manager_Action"
                ]
            ].copy()
            overstock_view["Days_of_Cover"] = overstock_view["Days_of_Cover"].round(2)
            st.dataframe(overstock_view, use_container_width=True, height=300)

#One product specific detail
def render_dashboard_product_details(filtered_df: pd.DataFrame, snapshot: pd.DataFrame, selected_product: str):
    st.subheader("Product Details")

    if selected_product == "All Products":
        st.info("Choose a product from the sidebar to see product-level details.")
        return

    product_history = filtered_df[filtered_df["Product ID"] == selected_product].copy()
    product_snapshot = snapshot[snapshot["Product ID"] == selected_product].copy()

    if product_history.empty or product_snapshot.empty:
        st.warning("No data available for the selected product under the current filters.")
        return

    info = product_snapshot.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Inventory", f"{int(info['Current_Inventory']):,}")
    c2.metric("Lead Time (days)", f"{float(info['Lead_Time']):.1f}")
    c3.metric("Reorder Point", f"{float(info['Reorder_Point']):.1f}")
    c4.metric("Suggested Order Qty", f"{float(info['Suggested_Order_Qty']):.1f}")

    summary_cols = st.columns(4)
    summary_cols[0].markdown(f"**Category**  \n{info['Category']}")
    summary_cols[1].markdown(f"**Region**  \n{info['Region']}")
    summary_cols[2].markdown(f"**Stock Status**  \n{info['Stock_Status']}")
    summary_cols[3].markdown(f"**Manager Action**  \n{info['Manager_Action']}")

    daily_history = (
        product_history.groupby("Date")
        .agg(
            Demand=("Demand", "sum"),
            Inventory_Level=("Inventory Level", "mean"),
            Units_Sold=("Units Sold", "sum")
        )
        .reset_index()
        .sort_values("Date")
    )

    fig1 = px.line(
        daily_history,
        x="Date",
        y=["Demand", "Inventory_Level", "Units_Sold"],
        title=f"Historical View for {selected_product}"
    )
    st.plotly_chart(fig1, use_container_width=True)

 


def render_dashboard_downloads(snapshot: pd.DataFrame):
    st.subheader("Download Reports")
    low_stock_report = snapshot[snapshot["Stock_Status"] == "Low Stock"].copy()
    overstock_report = snapshot[snapshot["Stock_Status"] == "Overstock"].copy()
    reorder_report = snapshot[snapshot["Suggested_Order_Qty"] > 0].copy()

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            label="Download Low Stock Report",
            data=low_stock_report.to_csv(index=False).encode("utf-8"),
            file_name="low_stock_report.csv",
            mime="text/csv"
        )
    with c2:
        st.download_button(
            label="Download Overstock Report",
            data=overstock_report.to_csv(index=False).encode("utf-8"),
            file_name="overstock_report.csv",
            mime="text/csv"
        )
    with c3:
        st.download_button(
            label="Download Reorder Recommendation Report",
            data=reorder_report.to_csv(index=False).encode("utf-8"),
            file_name="reorder_recommendations.csv",
            mime="text/csv"
        )





def render_dashboard(sales_df: pd.DataFrame, lead_df: pd.DataFrame):
    st.title("Inventory & Demand Dashboard")
    

    filtered_df, selected_product, selected_store, start_date, end_date = dashboard_apply_filters(sales_df)

    if filtered_df.empty:
        st.warning("No data matches the selected dashboard filters.")
        st.stop()

    snapshot, latest_date = build_inventory(filtered_df, lead_df)

    st.markdown(f"**Selected store:** {selected_store}")
    st.markdown(f"**Selected period:** {start_date} to {end_date}")
    st.markdown(f"**Latest snapshot date used for inventory status:** {latest_date.date()}")

    render_dashboard_kpis(snapshot)
    st.divider()
    render_dashboard_inventory_status(snapshot)
    st.divider()
    render_dashboard_alerts(snapshot)
    st.divider()
    render_dashboard_product_details(filtered_df, snapshot, selected_product)
    st.divider()

    st.subheader("Demand vs Seasonality")
    store_df = sales_df[sales_df["Store ID"] == selected_store].copy()
    product_list = sorted(filtered_df["Product ID"].unique().tolist())
    default_products = product_list[:min(5, len(product_list))]
    selected_products = st.multiselect(
        "Select Product(s) for Charts",
        options=product_list,
        default=default_products,
        key="dashboard_multiselect_products"
    )

    if selected_products:
        season_df = (
            store_df[store_df["Product ID"].isin(selected_products)]
            .groupby(["Seasonality", "Product ID"], as_index=False)["Demand"]
            .mean()
            .rename(columns={"Demand": "Average Demand"})
        )

        if not season_df.empty:
            season_order = sort_seasons(season_df["Seasonality"])
            season_df["Seasonality"] = pd.Categorical(season_df["Seasonality"], categories=season_order, ordered=True)
            season_df = season_df.sort_values(["Seasonality", "Product ID"])

            seasonality_figure, seasonality_axis = plt.subplots(figsize=(10, 5))
            for product in selected_products:
                product_data = season_df[season_df["Product ID"] == product]
                if not product_data.empty:
                    seasonality_axis.plot(
                        product_data["Seasonality"].astype(str),
                        product_data["Average Demand"],
                        marker="o",
                        label=product
                    )
            seasonality_axis.set_xlabel("Seasonality")
            seasonality_axis.set_ylabel("Average Demand")
            seasonality_axis.set_title(f"Demand vs Seasonality - Store {selected_store}")
            seasonality_axis.legend(title="Product", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.tight_layout()
            st.pyplot(seasonality_figure)

        st.subheader("Product Sales Over Time")
        sales_filter_col1, sales_filter_col2 = st.columns(2)
        with sales_filter_col1:
            time_range = st.selectbox(
                "Trend Over Time",
                ["Past 7 Days", "Past 30 Days", "Past 12 Months", "All Data"],
                index=0,
                key="dashboard_time_range"
            )
        with sales_filter_col2:
            time_granularity = st.radio(
                "Time Grouping",
                ["Daily", "Monthly", "Yearly"],
                horizontal=True,
                key="dashboard_time_granularity"
            )

        chart_df = store_df[store_df["Product ID"].isin(selected_products)].copy()
        chart_df = filter_by_time_range(chart_df, time_range)

        if not chart_df.empty:
            if time_granularity == "Daily":
                chart_df["Time Group"] = chart_df["Date"].dt.strftime("%Y-%m-%d")
            elif time_granularity == "Monthly":
                chart_df["Time Group"] = chart_df["Date"].dt.to_period("M").astype(str)
            else:
                chart_df["Time Group"] = chart_df["Date"].dt.to_period("Y").astype(str)

            sales_trend_df = chart_df.groupby(["Time Group", "Product ID"], as_index=False)["Units Sold"].sum()
            pivot_sales = sales_trend_df.pivot(index="Time Group", columns="Product ID", values="Units Sold").fillna(0)

            sales_trend_figure, sales_trend_axis = plt.subplots(figsize=(10, 5))
            for product in selected_products:
                if product in pivot_sales.columns:
                    sales_trend_axis.plot(pivot_sales.index.astype(str), pivot_sales[product], marker="o", label=product)

            sales_trend_axis.set_xlabel(time_granularity)
            sales_trend_axis.set_ylabel("Units Sold")
            sales_trend_axis.set_title(f"Product Sales Over Time - {time_range} - Store {selected_store}")
            sales_trend_axis.legend(title="Product", bbox_to_anchor=(1.02, 1), loc="upper left")
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(sales_trend_figure)
        else:
            st.warning("No chart data available for the selected filters.")


    st.divider()
    render_dashboard_downloads(snapshot)



# prediction demand helper function
def get_season_from_month(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"


def forecast_next_days_streamlit(
    original_df,
    model,
    selected_store,
    selected_product,
    days,
    le_store,
    le_product,
    feature_columns,
    future_promotion,
    future_weather
):
    #Get historical data for selected store-product pair
    item_hist = original_df[
        (original_df["Store ID"] == selected_store) &
        (original_df["Product ID"] == selected_product)
    ].sort_values("Date").copy()

  
    if len(future_promotion) != days or len(future_weather) != days:
        raise ValueError("Promotion and weather input length must match forecast days.")

    future_predictions = []
    demand_history = item_hist["Demand"].tolist()

    # Use last known row as baseline for future feature values
    last_row = item_hist.iloc[-1].copy()
    last_date = last_row["Date"]

    base_price = last_row.get("Price", 0)
    base_discount = last_row.get("Discount", 0)
    base_comp_price = last_row.get("Competitor Pricing", 0)
    base_inventory = last_row.get("Inventory Level", 0)
    base_units_sold = last_row.get("Units Sold", 0)
    base_units_ordered = last_row.get("Units Ordered", 0)

    base_category = last_row.get("Category", None)
    base_region = last_row.get("Region", None)

    #Forecast each day 
    for step in range(1, days + 1):
        future_date = last_date + pd.Timedelta(days=step)
        weather_value = future_weather[step - 1]
        promo_value = future_promotion[step - 1]
        future_seasonality = get_season_from_month(future_date.month)

        lag_values = {f"Lag_{i}_Demand": demand_history[-i] for i in range(1, 8)}
        rolling_3 = np.mean(demand_history[-3:])
        rolling_7 = np.mean(demand_history[-7:])

        row = {
            "Inventory Level": base_inventory,
            "Units Sold": base_units_sold,
            "Units Ordered": base_units_ordered,
            "Price": base_price,
            "Discount": base_discount,
            "Competitor Pricing": base_comp_price,
            "Promotion": promo_value,
            "StoreID_num": le_store.transform([selected_store])[0],
            "ProductID_num": le_product.transform([selected_product])[0],
            "Month": future_date.month,
            "Day": future_date.day,
            "DayOfWeek": future_date.dayofweek,
            "Price_Difference": base_comp_price - base_price,
            "Discount_Value": base_price * (base_discount / 100.0),
            "Rolling_3_Mean_Demand": rolling_3,
            "Rolling_7_Mean_Demand": rolling_7
        }

        row.update(lag_values)
        input_row = {col: 0 for col in feature_columns}

        for key, value in row.items():
            if key in input_row:
                input_row[key] = value

        # One-hot encode category
        if base_category is not None:
            category_col = f"Category_{base_category}"
            if category_col in input_row:
                input_row[category_col] = 1

         # One-hot encode region
        if base_region is not None:
            region_col = f"Region_{base_region}"
            if region_col in input_row:
                input_row[region_col] = 1

         # One-hot encode weather
        weather_col = f"Weather Condition_{weather_value}"
        if weather_col in input_row:
            input_row[weather_col] = 1

         # One-hot encode future season
        season_col = f"Seasonality_{future_seasonality}"
        if season_col in input_row:
            input_row[season_col] = 1

         # Convert to DataFrame in exact training column order
        row_df = pd.DataFrame([input_row], columns=feature_columns)
        pred = model.predict(row_df)[0]
        pred = max(0, pred)

        future_predictions.append({
            "Forecast Day": step,
            "Date": future_date,
            "Store ID": selected_store,
            "Product ID": selected_product,
            "Weather Condition": weather_value,
            "Promotion": promo_value,
            "Seasonality": future_seasonality,
            "Predicted Demand": round(pred, 2)
        })

        demand_history.append(pred)

    return pd.DataFrame(future_predictions)


######END HELPER FUNCTION#########

with st.sidebar:
    st.header("Navigation")
    selected_page = st.radio(
        "Go to",
        ["Dashboard", "Demand Prediction", "Product Management"],
        index=0
    )

raw_sales_df = pd.read_csv(DEFAULT_SALES_PATH)
sales_df = prepare_sales_data(raw_sales_df)

lead_df = pd.read_csv(DEFAULT_LEAD_TIME_PATH)

data = sales_df.copy()


#Page-selection
if selected_page == "Dashboard":
    render_dashboard(sales_df, lead_df)

elif selected_page == "Demand Prediction":
    st.title("Prediction Demand")
    st.caption("Forecast future demand for a selected store-product using promotion and weather inputs.")

    store_list = sorted(sales_df["Store ID"].dropna().unique().tolist())
    prediction_store = st.selectbox("Select Store", store_list)

    store_data = sales_df[sales_df["Store ID"] == prediction_store].copy()
    if store_data.empty:
        st.warning("No sales data available for the selected store.")
        st.stop()

    prediction_products = sorted(
        sales_df[sales_df["Store ID"] == prediction_store]["Product ID"].unique().tolist()
    )

    pred_col1, pred_col2 = st.columns(2)
    with pred_col1:
        selected_product = st.selectbox("Select Product", prediction_products)
    with pred_col2:
        forecast_days = st.selectbox("Forecast Days", [1, 2, 3, 4, 5, 6, 7], index=2)

    st.markdown("### Future Input Settings")
    weather_options = sorted(sales_df["Weather Condition"].dropna().astype(str).unique().tolist()) if "Weather Condition" in sales_df.columns else ["Sunny", "Rainy", "Cloudy"]

    future_promotion = []
    future_weather = []
    for day in range(1, forecast_days + 1):
        day_col1, day_col2 = st.columns(2)
        with day_col1:
            promo = st.selectbox(f"Day {day} Promotion", [0, 1], key=f"promo_{day}")
        with day_col2:
            weather = st.selectbox(f"Day {day} Weather", weather_options, key=f"weather_{day}")
        future_promotion.append(promo)
        future_weather.append(weather)

    if st.button("Predict Demand"):
        try:
            future_df = forecast_next_days_streamlit(
                original_df=sales_df,
                model=model,
                selected_store=prediction_store,
                selected_product=selected_product,
                days=forecast_days,
                le_store=le_store,
                le_product=le_product,
                feature_columns=feature_columns,
                future_promotion=future_promotion,
                future_weather=future_weather
            )

            item_history = sales_df[
                (sales_df["Store ID"] == prediction_store) &
                (sales_df["Product ID"] == selected_product)
            ].sort_values("Date").copy()

            current_stock = item_history.iloc[-1]["Inventory Level"]
            std_demand = item_history["Demand"].std()

            lead_row = lead_df[
                (lead_df["Store ID"] == prediction_store) &
                (lead_df["Product ID"] == selected_product)
            ]

            #inventory control formula
            lead_time = float(lead_row.iloc[0]["Lead Time"]) if not lead_row.empty else 1
            safety_stock = std_demand * np.sqrt(lead_time)


            projected_stock = current_stock
            projected_stocks = []
            for pred in future_df["Predicted Demand"]:
                projected_stocks.append(round(projected_stock, 2))
                projected_stock = max(0, projected_stock - pred)

            future_df["Lead Time"] = round(lead_time, 2)
            future_df["Safety Stock"] = round(safety_stock, 2)
            future_df["Reorder Point"] = ((future_df["Predicted Demand"] * lead_time) + safety_stock).round(2)
            future_df["Projected Stock"] = projected_stocks

            def get_status(projected_stock, reorder_point):
                if projected_stock <= reorder_point:
                    return "Reorder Now"
                elif projected_stock <= reorder_point * 1.25:
                    return "Monitor"
                return "Sufficient"

            future_df["Status"] = future_df.apply(
                lambda row: get_status(row["Projected Stock"], row["Reorder Point"]),
                axis=1
            )

            st.success("Prediction completed.")
            st.dataframe(
                future_df[[
                    "Forecast Day", "Date", "Predicted Demand", "Projected Stock",
                    "Lead Time", "Safety Stock", "Reorder Point", "Status",
                    "Weather Condition", "Promotion", "Seasonality"
                ]],
                use_container_width=True
            )

           

        except Exception as error:
            st.error()

elif selected_page == "Product Management":
    st.title("Product Management")
    crud_tab1, crud_tab2, crud_tab3 = st.tabs(["Create", "Update Latest Record", "Delete Product History"])

    with crud_tab1:
        st.subheader("Add New Product Record")

        with st.form("create_form"):
            c1, c2, c3 = st.columns(3)
            store_id = c1.text_input("Store ID", "S001")
            product_id = c2.text_input("Product ID", "P9999")
            date_val = c3.date_input("Date")

            c4, c5, c6 = st.columns(3)
            inventory_level = c4.number_input("Inventory Level", min_value=0, value=100)
            units_sold = c5.number_input("Units Sold", min_value=0, value=10)
            units_ordered = c6.number_input("Units Ordered", min_value=0, value=0)

            c7, c8, c9 = st.columns(3)
            demand = c7.number_input("Demand", min_value=0, value=10)
            price = c8.number_input("Price", min_value=0.0, value=100.0)
            discount = c9.number_input("Discount", min_value=0.0, value=0.0)

            c10, c11, c12 = st.columns(3)
            competitor_pricing = c10.number_input("Competitor Pricing", min_value=0.0, value=100.0)
            category = c11.text_input("Category", "Electronics")
            region = c12.text_input("Region", "North")

            c13, c14, c15 = st.columns(3)
            weather = c13.text_input("Weather Condition", "Sunny")
            seasonality = c14.text_input("Seasonality", "Summer")
            epidemic = c15.number_input("Epidemic", min_value=0, max_value=1, value=0)

            submitted = st.form_submit_button("Add Record")
            if submitted:
                new_row = {
                    "Date": pd.to_datetime(date_val),
                    "Store ID": store_id,
                    "Product ID": product_id,
                    "Inventory Level": inventory_level,
                    "Units Sold": units_sold,
                    "Units Ordered": units_ordered,
                    "Demand": demand,
                    "Price": price,
                    "Discount": discount,
                    "Competitor Pricing": competitor_pricing,
                    "Category": category,
                    "Region": region,
                    "Weather Condition": weather,
                    "Seasonality": seasonality,
                    "Epidemic": epidemic
                }

                updated_df = pd.concat([data, pd.DataFrame([new_row])], ignore_index=True)
                updated_df["Date"] = pd.to_datetime(updated_df["Date"])
                updated_df = updated_df.sort_values(["Store ID", "Product ID", "Date"]).copy()
                save_data(updated_df)
                st.success("New record added successfully.")
                st.rerun()

    with crud_tab2:
        st.subheader("Update Latest Record for a Store-Product Pair")
        store_ids = sorted(data["Store ID"].unique())
        selected_store = st.selectbox("Select Store", store_ids, key="upd_store")
        product_ids = sorted(data[data["Store ID"] == selected_store]["Product ID"].unique())
        selected_product = st.selectbox("Select Product", product_ids, key="upd_product")

        hist = get_store_product_history(data, selected_store, selected_product)
        if hist.empty:
            st.warning("No records found.")
        else:
            latest = hist.iloc[-1]
            with st.form("update_form"):
                inventory_level = st.number_input("Inventory Level", min_value=0.0, value=safe_float(latest.get("Inventory Level", 0)))
                units_sold = st.number_input("Units Sold", min_value=0.0, value=safe_float(latest.get("Units Sold", 0)))
                units_ordered = st.number_input("Units Ordered", min_value=0.0, value=safe_float(latest.get("Units Ordered", 0)))
                demand = st.number_input("Demand", min_value=0.0, value=safe_float(latest.get("Demand", 0)))
                price = st.number_input("Price", min_value=0.0, value=safe_float(latest.get("Price", 0)))
                discount = st.number_input("Discount", min_value=0.0, value=safe_float(latest.get("Discount", 0)))
                competitor_pricing = st.number_input("Competitor Pricing", min_value=0.0, value=safe_float(latest.get("Competitor Pricing", 0)))

                submitted = st.form_submit_button("Update Latest Record")
                if submitted:
                    idx = hist.index[-1]
                    data.loc[idx, "Inventory Level"] = inventory_level
                    data.loc[idx, "Units Sold"] = units_sold
                    data.loc[idx, "Units Ordered"] = units_ordered
                    data.loc[idx, "Demand"] = demand
                    data.loc[idx, "Price"] = price
                    data.loc[idx, "Discount"] = discount
                    data.loc[idx, "Competitor Pricing"] = competitor_pricing

                    save_data(data.sort_values(["Store ID", "Product ID", "Date"]).copy())
                    st.success("Latest record updated successfully.")
                    st.rerun()

    with crud_tab3:
        st.subheader("Delete Latest Record for a Store-Product Pair")
        store_ids = sorted(data["Store ID"].unique())
        selected_store = st.selectbox("Select Store", store_ids, key="del_store")
        product_ids = sorted(data[data["Store ID"] == selected_store]["Product ID"].unique())
        selected_product = st.selectbox("Select Product", product_ids, key="del_product")

        hist = get_store_product_history(data, selected_store, selected_product)

        if not hist.empty:
            st.dataframe(hist.tail(1), use_container_width=True)

        confirm_delete = st.checkbox("I understand this will delete only the latest record for this store-product pair.")

        if st.button("Delete Latest Record"):
            if not confirm_delete:
                st.warning("Please confirm deletion first.")
            else:
                if hist.empty:
                    st.warning("No records found to delete.")
                else:
                    latest_idx = hist.index[-1]
                    updated_df = data.drop(index=latest_idx).copy()
                    save_data(updated_df.sort_values(["Store ID", "Product ID", "Date"]).copy())
                    st.success("Latest record deleted successfully.")
                st.rerun()
