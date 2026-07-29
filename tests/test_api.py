from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def sample_car():
    return {
        "Make": "Toyota",
        "Model": "Camry",
        "Year": 2020,
        "Fuel_Type": "Petrol",
        "Transmission": "Automatic",
        "Engine_Size": 2.5,
        "Mileage": 30000,
        "Horsepower": 203,
        "Torque": 250,
        "Owners": 1,
        "Accident_History": 0,
        "Service_History": "Full",
        "Color": "Black",
        "Body_Type": "Sedan",
        "Drivetrain": "FWD",
        "Fuel_Efficiency": 15.2,
        "Location": "CA"
    }


def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict():
    response = client.post("/predict-harga", json=sample_car())
    assert response.status_code == 200
    assert "predicted_price" in response.json()


def test_invalid_request():
    response = client.post("/predict-harga", json={})
    assert response.status_code == 422


def test_newer_car_prediction():
    car_old = sample_car()
    car_new = sample_car()

    car_old["Year"] = 2018
    car_new["Year"] = 2022

    old_price = client.post("/predict-harga", json=car_old).json()["predicted_price"]
    new_price = client.post("/predict-harga", json=car_new).json()["predicted_price"]

    assert new_price >= old_price


def test_higher_mileage_prediction():
    low = sample_car()
    high = sample_car()

    low["Mileage"] = 10000
    high["Mileage"] = 120000

    low_price = client.post("/predict-harga", json=low).json()["predicted_price"]
    high_price = client.post("/predict-harga", json=high).json()["predicted_price"]

    assert low_price >= high_price