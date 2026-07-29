from fastapi import FastAPI

from app.schema import CarInput
from app.predictor import predict_price

app = FastAPI(
    title="Used Car Price Prediction API",
    description="UAS Machine Learning End-to-End",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "project": "Used Car Price Prediction",
        "nim": "1001240022",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict-harga")
def predict(data: CarInput):

    result = predict_price(data.model_dump())

    return {
        "status": "success",
        "predicted_price": round(result, 2),
        "unit": "Selling_Price",
        "message": "Prediction generated successfully"
    }