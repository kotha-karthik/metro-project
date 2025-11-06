# predictor/views.py

from django.shortcuts import render, redirect
from django.conf import settings
import pandas as pd
import plotly.express as px
from tensorflow.keras.models import load_model
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import os
import joblib

# ✅ Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'hyderabad_metro.csv')

# ✅ Load dataset once globally
metro_df = pd.read_csv(DATA_PATH)
metro_df['DateTime'] = pd.to_datetime(metro_df['DateTime'], errors='coerce')

# ✅ Preprocessing function for LSTM scaling
def preprocess_input(features):
    scaler = MinMaxScaler()
    return scaler.fit_transform(features)


# ========================================
# 1️⃣ Landing Page
# ========================================
def base_landing(request):
    return render(request, "predictor/base.html")


# ========================================
# 2️⃣ Home Page
# ========================================
def home(request):
    metro_info = {
        "Red Line": [
            "Miyapur", "JNTU College", "KPHB Colony", "Kukatpally", "Ameerpet",
            "SR Nagar", "Erragadda", "Esi Hospital", "Moosapet",
            "Bharat Nagar", "Lakdikapul", "MG Bus Station"
        ],
        "Blue Line": [
            "Nagole", "Uppal", "Stadium", "NGRI", "Habsiguda", "Tarnaka",
            "Mettuguda", "Secunderabad", "Parade Ground", "Ameerpet",
            "Madhapur", "Raidurg"
        ],
        "Green Line": [
            "JBS Parade Ground", "Gandhi Hospital", "Musheerabad", "RTC X Roads",
            "Narayanguda", "Chikkadpally", "Sultan Bazar", "MG Bus Station"
        ]
    }

    total_rows = metro_df.shape[0]
    columns = metro_df.columns.tolist()

    return render(request, "predictor/home.html", {
        "total_rows": total_rows,
        "columns": columns,
        "metro_info": metro_info
    })


# ========================================
# 3️⃣ Explore Data (First 5 records)
# ========================================
def explore_data(request):
    sample_data = metro_df.head(5).to_html(classes="table table-striped table-hover", index=False)
    return render(request, "predictor/explore.html", {"sample_data": sample_data})


# ========================================
# 4️⃣ Real-Time Analysis
# ========================================
def real_time_analysis(request):
    import plotly.express as px
    import plotly.graph_objects as go
    import pandas as pd

    csv_path = os.path.join(settings.BASE_DIR, 'predictor', 'data', 'hyderabad_metro.csv')
    df = pd.read_csv(csv_path)

    # Convert DateTime column
    df['DateTime'] = pd.to_datetime(df['DateTime'], errors='coerce', dayfirst=True)

    # Handle filters
    start_date = request.GET.get('start_date')
    end_date = request.GET.get('end_date')
    chart = request.GET.get('chart', 'all')

    if start_date and end_date:
        df = df[(df['DateTime'] >= start_date) & (df['DateTime'] <= end_date)]

    charts = []

    # ✅ Chart 1: Top 10 Stations by Passenger Count
    if chart in ['1', 'all']:
        fig1 = px.bar(df.groupby('From_Station')['Passenger_Count'].sum().nlargest(10).reset_index(),
                      x='From_Station', y='Passenger_Count',
                      title='Top 10 Stations by Passenger Count',
                      color='Passenger_Count', color_continuous_scale='Viridis')
        charts.append(fig1.to_html(full_html=False))

    # ✅ Chart 2: Avg Passengers by Metro Line
    if chart in ['2', 'all']:
        fig2 = px.box(df, x='Signal_Status', y='Passenger_Count', color='Signal_Status',
                      title='Passenger Count by Signal Status (Proxy for Line Activity)')
        charts.append(fig2.to_html(full_html=False))

    # ✅ Chart 3: Passenger Flow Over Time
    if chart in ['3', 'all']:
        df_sorted = df.sort_values('DateTime')
        fig3 = px.line(df_sorted, x='DateTime', y='Passenger_Count', title='Passenger Flow Over Time',
                       color_discrete_sequence=['#1f77b4'])
        charts.append(fig3.to_html(full_html=False))

    # ✅ Chart 4: Passenger Count vs Weather
    if chart in ['4', 'all']:
        fig4 = px.box(df, x='Weather', y='Passenger_Count', color='Weather',
                      title='Passenger Count by Weather Condition')
        charts.append(fig4.to_html(full_html=False))

    # ✅ Chart 5: Events Impact
    if chart in ['5', 'all']:
        fig5 = px.bar(df.groupby('IS_Event_Type')['Passenger_Count'].mean().reset_index(),
                      x='IS_Event_Type', y='Passenger_Count',
                      title='Average Passenger Count During Events',
                      color='IS_Event_Type')
        charts.append(fig5.to_html(full_html=False))

    # ✅ Chart 6: Feature Correlation Heatmap
    if chart in ['6', 'all']:
        numeric_cols = df.select_dtypes(include='number')
        corr = numeric_cols.corr()
        fig6 = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale='RdBu'))
        fig6.update_layout(title='Feature Correlation Heatmap', height=600)
        charts.append(fig6.to_html(full_html=False))

    # ✅ Chart 7: Avg Passengers per Day of Week
    if chart in ['7', 'all']:
        df['DayOfWeek'] = df['DateTime'].dt.day_name()
        fig7 = px.bar(df.groupby('DayOfWeek')['Passenger_Count'].mean().reset_index(),
                      x='DayOfWeek', y='Passenger_Count', color='DayOfWeek',
                      title='Average Passengers per Day of Week')
        charts.append(fig7.to_html(full_html=False))

    return render(request, 'predictor/real_time.html', {
        'charts': charts,
        'start_date': start_date,
        'end_date': end_date,
        'chart': chart
    })


# ========================================
# 5️⃣ Train Model — Load metrics + visualize
# ========================================
def train_model_view(request):
    import plotly.graph_objects as go

    # ✅ Static model performance values
    metrics = {
        "LightGBM": {
            "R2_Score": 0.8102607080900283,
            "MAE": 15.36003184741755,
            "MSE": 1963.9121012900646,
        },
        "XGBoost": {
            "R2_Score": 0.8312162860343375,
            "MAE": 12.650784753901618,
            "MSE": 1747.0096732263855,
        },
        "LSTM_MGCN_EFA": {
            "R2_Score": 0.233221286,
            "MAE": 60.670732695225304,
            "MSE": 10350.589214871095,
        },
    }

    # ✅ Identify best model
    best_model = max(metrics.items(), key=lambda x: x[1]["R2_Score"])[0]

    # ✅ Prepare data for R² bar chart
    models = list(metrics.keys())
    r2_scores = [metrics[m]["R2_Score"] for m in models]

    # ✅ Create R² bar chart only
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=models,
        y=r2_scores,
        name="R² Score",
        marker_color=["#43a047", "#1e88e5", "#f4511e"]  # Green, Blue, Orange
    ))

    fig.update_layout(
        title=f"🚀 Model R² Score Comparison (Best Model: {best_model})",
        xaxis_title="Model Name",
        yaxis_title="R² Score",
        template="plotly_dark",
        height=450,
    )

    graph_html = fig.to_html(full_html=False)

    # ✅ Render page
    return render(
        request,
        "predictor/train_model.html",
        {
            "metrics": metrics,
            "graph_html": graph_html,
            "error_message": None,
            "best_model": best_model,
        },
    )

# ========================================
# 6️⃣ Prediction — Use best-performing model
# ========================================
def passenger_prediction(request):
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "models", "trained")

        # ✅ Load trained XGBoost model
        xgb_path = os.path.join(model_dir, "xgboost_model.pkl")
        xgb_model = joblib.load(xgb_path)

        # ✅ Load saved encoders
        encoders = {}
        for col in ["From_Station", "To_Station", "Weather", "IS_Event_Type"]:
            encoders[col] = joblib.load(os.path.join(model_dir, f"{col}_encoder.pkl"))

        # ✅ Load scaler
        scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))

        # ✅ Load dataset for dropdowns
        data_path = os.path.join(base_dir, "data", "hyderabad_metro.csv")
        df = pd.read_csv(data_path)
        stations = sorted(df["From_Station"].unique().tolist())
        weather_options = sorted(df["Weather"].unique().tolist())
        event_options = sorted(df["IS_Event_Type"].unique().tolist())

        result, error = None, None

        if request.method == "POST":
            from_station = request.POST.get("from_station")
            to_station = request.POST.get("to_station")
            weather = request.POST.get("weather")
            event = request.POST.get("event")

            if not all([from_station, to_station, weather, event]):
                error = "⚠️ Please select all four fields: From Station, To Station, Weather, and Event."
            else:
                # ✅ Encode input categorical values
                fs_val = encoders["From_Station"].transform([from_station])[0]
                ts_val = encoders["To_Station"].transform([to_station])[0]
                w_val = encoders["Weather"].transform([weather])[0]
                e_val = encoders["IS_Event_Type"].transform([event])[0]

                # ✅ Use mean for all numeric values
                mean_vals = df[
                    ["Fare", "Temperature_C", "Humidity_pct", "Speed_kmph",
                     "Trip_Duration_Minutes", "Ticket_Sold", "Revenue",
                     "Train_Occupancy_pct", "Energy_Consumption_kWh",
                     "CO2_Emission_kg", "Station_Capacity", "OD_Flow_Ratio"]
                ].mean().to_list()

                # ✅ Combine into a single row
                input_data = np.array([[fs_val, ts_val, w_val, e_val] + mean_vals])

                # ✅ Scale and predict
                scaled_input = scaler.transform(input_data)
                prediction = xgb_model.predict(scaled_input)[0]
                result = int(round(prediction))

        return render(request, "predictor/predict.html", {
            "stations": stations,
            "weather_options": weather_options,
            "event_options": event_options,
            "result": result,
            "best_model": "XGBoost",
            "error": error,
        })

    except Exception as e:
        return render(request, "predictor/predict.html", {
            "result": None,
            "error": f"⚠️ Prediction failed: {str(e)}",
        })

# ========================================
# 7️⃣ Logout
# ========================================
def logout_view(request):
    return redirect("base_landing")
