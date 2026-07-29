import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.joblib")

model = joblib.load(MODEL_PATH)

def predict_price(data):
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    return float(prediction)