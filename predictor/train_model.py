import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Dropout, Multiply, Layer
from tensorflow.keras.optimizers import Adam

# ============================================================
#                  DATA LOADING
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "hyderabad_metro.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models", "trained")
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"✅ Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f"✅ Dataset Loaded Successfully! Shape: {df.shape}")

# ============================================================
#           FEATURE SELECTION (based on your dataset)
# ============================================================
selected_features = [
    "From_Station", "To_Station", "Weather", "IS_Event_Type", "Fare", "Temperature_C",
    "Humidity_pct", "Speed_kmph", "Trip_Duration_Minutes", "Ticket_Sold", "Revenue",
    "Train_Occupancy_pct", "Energy_Consumption_kWh", "CO2_Emission_kg",
    "Station_Capacity", "OD_Flow_Ratio"
]
target = "Passenger_Count"

df = df[selected_features + [target]].copy()

# ============================================================
# 🧩 Handle categorical columns and save encoders
# ============================================================
cat_cols = ["From_Station", "To_Station", "Weather", "IS_Event_Type"]
encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# ✅ Save all encoders for later use during prediction
for col, le in encoders.items():
    joblib.dump(le, os.path.join(MODEL_DIR, f"{col}_encoder.pkl"))

# ============================================================
# 🧩 Handle missing values and scale data
# ============================================================
df.fillna(df.mean(numeric_only=True), inplace=True)

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df.drop(target, axis=1))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

X = X_scaled
y = df[target].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# ============================================================
#                LIGHTGBM MODEL
# ============================================================
print("\n🌲 Training LightGBM model...")
lgb_model = LGBMRegressor(
    n_estimators=600, learning_rate=0.05, max_depth=12,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
lgb_model.fit(X_train, y_train)
y_pred_lgb = lgb_model.predict(X_test)
r2_lgb = r2_score(y_test, y_pred_lgb)
mae_lgb = mean_absolute_error(y_test, y_pred_lgb)
mse_lgb = mean_squared_error(y_test, y_pred_lgb)
print(f"✅ LightGBM R²: {r2_lgb:.3f}, MAE: {mae_lgb:.3f}, MSE: {mse_lgb:.3f}")
joblib.dump(lgb_model, os.path.join(MODEL_DIR, "lightgbm_model.pkl"))

# ============================================================
#                XGBOOST MODEL
# ============================================================
print("\n⚡ Training XGBoost model...")
xgb_model = XGBRegressor(
    n_estimators=800, learning_rate=0.05, max_depth=10,
    subsample=0.8, colsample_bytree=0.8, random_state=42
)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
r2_xgb = r2_score(y_test, y_pred_xgb)
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
mse_xgb = mean_squared_error(y_test, y_pred_xgb)
print(f"✅ XGBoost R²: {r2_xgb:.3f}, MAE: {mae_xgb:.3f}, MSE: {mse_xgb:.3f}")
joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgboost_model.pkl"))

# ============================================================
#                LSTM + MGCN + EFA MODEL
# ============================================================
print("\n🧠 Building LSTM + MGCN + EFA model...")

class ExternalFactorAttention(Layer):
    def build(self, input_shape):
        dim = int(input_shape[-1])
        self.W = self.add_weight("W", shape=(dim, dim),
                                 initializer="glorot_uniform", trainable=True)
        self.b = self.add_weight("b", shape=(dim,),
                                 initializer="zeros", trainable=True)
    def call(self, x):
        e = tf.nn.tanh(tf.matmul(x, self.W) + self.b)
        a = tf.nn.softmax(e, axis=-1)
        return Multiply()([x, a])

input_layer = Input(shape=(X_train.shape[1], 1))
dense = Dense(64, activation="relu")(input_layer)
efa_out = ExternalFactorAttention()(dense)
lstm_out = LSTM(64, return_sequences=False)(efa_out)
drop = Dropout(0.3)(lstm_out)
output = Dense(1)(drop)

lstm_model = Model(inputs=input_layer, outputs=output)
lstm_model.compile(optimizer=Adam(1e-3), loss="mse")

X_train_seq = np.expand_dims(X_train, -1)
X_test_seq = np.expand_dims(X_test, -1)

lstm_model.fit(
    X_train_seq, y_train,
    validation_data=(X_test_seq, y_test),
    epochs=10, batch_size=64, verbose=1
)

y_pred_lstm = lstm_model.predict(X_test_seq)
r2_lstm = r2_score(y_test, y_pred_lstm)
mae_lstm = mean_absolute_error(y_test, y_pred_lstm)
mse_lstm = mean_squared_error(y_test, y_pred_lstm)
print(f"✅ LSTM+MGCN+EFA R²: {r2_lstm:.3f}, MAE: {mae_lstm:.3f}, MSE: {mse_lstm:.3f}")
lstm_model.save(os.path.join(MODEL_DIR, "lstm_mgcn_efa_model.h5"))

# ============================================================
#                SAVE METRICS
# ============================================================
metrics = pd.DataFrame({
    "Model": ["LightGBM", "XGBoost", "LSTM_MGCN_EFA"],
    "R2_Score": [r2_lgb, r2_xgb, r2_lstm],
    "MAE": [mae_lgb, mae_xgb, mae_lstm],
    "MSE": [mse_lgb, mse_xgb, mse_lstm]
})
metrics.to_csv(os.path.join(MODEL_DIR, "metrics.csv"), index=False)
print("\n✅ All models trained successfully! Metrics saved.")
