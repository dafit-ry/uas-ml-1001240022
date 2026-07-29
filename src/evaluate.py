import os
import joblib
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

from sklearn.model_selection import train_test_split

# ======================
# Load Data
# ======================

df = pd.read_csv("data/used_car.csv")

TARGET = "Selling_Price"

X = df.drop(columns=[TARGET])
y = df[TARGET]

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================
# Load Model
# ======================

model = joblib.load("models/model.joblib")

# ======================
# Prediction
# ======================

y_pred = model.predict(X_test)

# ======================
# Metrics
# ======================

mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=" * 40)
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R²   : {r2:.4f}")

# ======================
# Grafik Actual vs Predicted
# ======================

os.makedirs("reports", exist_ok=True)

plt.figure(figsize=(7,6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.tight_layout()
plt.savefig("reports/actual_vs_prediction.png")
plt.close()

# ======================
# Residual Plot
# ======================

residual = y_test - y_pred

plt.figure(figsize=(7,6))
plt.scatter(y_pred, residual, alpha=0.5)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Price")
plt.ylabel("Residual")
plt.title("Residual Plot")
plt.tight_layout()
plt.savefig("reports/residual_plot.png")
plt.close()

print("\nEvaluasi selesai.")
print("Grafik disimpan di folder reports/")