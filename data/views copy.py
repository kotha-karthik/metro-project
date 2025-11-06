# predictor/views.py

from django.shortcuts import render, redirect
from django.conf import settings
import pandas as pd
import plotly.express as px
from tensorflow.keras.models import load_model
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
import os
import numpy as np
import pandas as pd
from django.shortcuts import render, redirect
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.models import load_model

import os
import numpy as np
import pandas as pd
from django.shortcuts import render, redirect
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ✅ Import required libraries
import os
import pandas as pd
import numpy as np
from django.shortcuts import render, redirect
from django.conf import settings
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ✅ Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'hyderabad_metro.csv')

# ✅ Load dataset once globally
metro_df = pd.read_csv(DATA_PATH)
metro_df['DateTime'] = pd.to_datetime(metro_df['DateTime'], errors='coerce')

# ✅ Preprocessing function for scaling inputs (used by LSTM only)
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
    # Metro Line information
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

    total_rows = df.shape[0]
    columns = df.columns.tolist()

    return render(request, "predictor/home.html", {
        "total_rows": total_rows,
        "columns": columns,
        "metro_info": metro_info
    })


# ========================================
# 3️⃣ Explore Data (First 5 records)
# ========================================
def explore_data(request):
    sample_data = df.head(5).to_html(classes="table table-striped table-hover", index=False)
    return render(request, "predictor/explore.html", {"sample_data": sample_data})

# ========================================
# 4️⃣ Real-Time Analysis with dropdown + datetime filter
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
# 5️⃣ Train Model — Load existing LSTM model
# ========================================
def train_model_view(request):
    import plotly.graph_objects as go
    import os
    import pandas as pd
    from django.conf import settings

    metrics_path = os.path.join(settings.BASE_DIR, 'predictor', 'models', 'trained', 'metrics.csv')
    metrics = {}
    graph_html = ""
    error_message = None

    if os.path.exists(metrics_path):
        df_metrics = pd.read_csv(metrics_path)

        # ✅ Normalize columns (make lowercase for safe access)
        df_metrics.columns = [c.strip().lower() for c in df_metrics.columns]

        # ✅ Check for required columns (based on your file)
        required_cols = {'model', 'r2_score', 'mae', 'mse'}
        if not required_cols.issubset(set(df_metrics.columns)):
            error_message = f"⚠️ metrics.csv file is missing one or more required columns: {required_cols}"
        else:
            for _, row in df_metrics.iterrows():
                model = row['model']
                metrics[model] = {
                    'R2_Score': float(row['r2_score']),
                    'MAE': float(row['mae']),
                    'MSE': float(row['mse'])
                }

            # ✅ Find best model
            best_model = max(metrics.items(), key=lambda x: x[1]['R2_Score'])[0]

            # ✅ Create bar chart
            models = list(metrics.keys())
            r2_scores = [metrics[m]['R2_Score'] for m in models]
            mae_scores = [metrics[m]['MAE'] for m in models]
            mse_scores = [metrics[m]['MSE'] for m in models]

            fig = go.Figure()
            fig.add_trace(go.Bar(x=models, y=r2_scores, name='R² Score', marker_color='green'))
            fig.add_trace(go.Bar(x=models, y=mae_scores, name='MAE', marker_color='orange'))
            fig.add_trace(go.Bar(x=models, y=mse_scores, name='MSE', marker_color='red'))

            fig.update_layout(
                title=f"Model Performance Comparison (Best Model: {best_model})",
                xaxis_title="Models",
                yaxis_title="Score",
                barmode='group',
                template='plotly_dark',
                height=500
            )

            graph_html = fig.to_html(full_html=False)
    else:
        error_message = "⚠️ Metrics file not found. Please train the models first."

    return render(request, 'predictor/train_model.html', {
        'metrics': metrics,
        'graph_html': graph_html,
        'error_message': error_message,
    })



# ========================================
# 6️⃣ Prediction — Use best-performing model dynamically
# ========================================
def passenger_prediction(request):
    import joblib
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    prediction_result = None
    error = None

    # Dropdown options
    stations = sorted(metro_df['From_Station'].unique().tolist())
    weather_options = metro_df['Weather'].unique().tolist()
    event_options = metro_df['IS_Event_Type'].unique().tolist()

    # Load metrics and find best model
    metrics_path = os.path.join(settings.BASE_DIR, 'predictor', 'models', 'trained', 'metrics.csv')
    df_metrics = pd.read_csv(metrics_path)
    best_model_name = df_metrics.loc[df_metrics['R2_Score'].idxmax(), 'Model']

    model_path = os.path.join(settings.BASE_DIR, 'predictor', 'models', 'trained', f"{best_model_name.lower()}_model.pkl")

    # Load model (XGB or LGB)
    if 'xgb' in best_model_name.lower():
        model = joblib.load(model_path)
    elif 'lightgbm' in best_model_name.lower():
        model = joblib.load(model_path)
    else:
        model = load_model(os.path.join(settings.BASE_DIR, 'predictor', 'models', 'trained', 'lstm_model.h5'))

    if request.method == "POST":
        prediction_type = request.POST.get("prediction_type")

        try:
            # =============================
            # Type 1️⃣ — From/To Station
            # =============================
            if prediction_type == "station":
                from_station = request.POST.get("from_station")
                to_station = request.POST.get("to_station")

                # Use historical average as base + small random variation
                base_df = metro_df[(metro_df['From_Station'] == from_station) & 
                                   (metro_df['To_Station'] == to_station)]

                if not base_df.empty:
                    X_input = base_df.select_dtypes(include=['number']).mean().values.reshape(1, -1)
                else:
                    X_input = np.random.rand(1, 10)

            # =============================
            # Type 2️⃣ — Weather + Event
            # =============================
            elif prediction_type == "weather_event":
                weather = request.POST.get("weather")
                event = request.POST.get("event")

                base_df = metro_df[(metro_df['Weather'] == weather) & 
                                   (metro_df['IS_Event_Type'] == event)]

                if not base_df.empty:
                    X_input = base_df.select_dtypes(include=['number']).mean().values.reshape(1, -1)
                else:
                    X_input = np.random.rand(1, 10)

            # Predict based on model type
            if 'xgb' in best_model_name.lower() or 'lightgbm' in best_model_name.lower():
                prediction_result = float(model.predict(X_input)[0])
            else:
                X_scaled = X_input / np.max(X_input)
                X_scaled = X_scaled.reshape((X_scaled.shape[0], 1, X_scaled.shape[1]))
                prediction_result = float(model.predict(X_scaled)[0][0])

            prediction_result = round(prediction_result, 2)

        except Exception as e:
            error = f"Prediction Error: {str(e)}"

    return render(request, "predictor/predict.html", {
        "result": prediction_result,
        "error": error,
        "stations": stations,
        "weather_options": weather_options,
        "event_options": event_options,
    })


# ========================================
# 7️⃣ Logout
# ========================================
def logout_view(request):
    return redirect("base_landing")
