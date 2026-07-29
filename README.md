# Used Car Price Prediction API

## Deskripsi

Project ini merupakan implementasi Machine Learning End-to-End untuk memprediksi harga jual mobil bekas menggunakan algoritma Machine Learning dan FastAPI.

Model dibangun menggunakan Scikit-Learn Pipeline sehingga seluruh proses preprocessing dan model tersimpan dalam satu file `model.joblib`.

---

## Dataset

- Nama Dataset : Used Car Price Prediction
- Jumlah Data : 5500
- Jumlah Fitur : 17
- Target : Selling_Price

Sumber Dataset:
https://www.kaggle.com/datasets/deeplumiere/automobile-market-analytics-dataset

---

## Teknologi

- Python 3.14
- FastAPI
- Scikit-Learn
- Pandas
- NumPy
- Joblib
- Pytest

---

## Struktur Project

```
app/
data/
models/
reports/
src/
tests/
README.md
requirements.txt
requirements-dev.txt
```

---

## Instalasi

```bash
git clone <repository>

cd UAS-ML-1001240022

python -m venv .venv

.venv\Scripts\activate

pip install -r requirements.txt
```

---

## Training Model

```bash
python src/train.py
```

Model akan disimpan pada

```
models/model.joblib
```

beserta metadata

```
models/metadata.json
```

---

## Menjalankan API

```bash
uvicorn app.main:app --reload
```

Swagger

```
http://127.0.0.1:8000/docs
```

---

## Menjalankan Testing

```bash
python -m pytest tests/ -v
```

---

## Contoh Request

```json
{
  "Make":"Toyota",
  "Model":"Avanza",
  "Year":2020,
  "Fuel_Type":"Petrol",
  "Transmission":"Manual",
  "Engine_Size":1.5,
  "Mileage":45000,
  "Horsepower":103,
  "Torque":136,
  "Owners":1,
  "Accident_History":0,
  "Service_History":"Full Service",
  "Color":"White",
  "Body_Type":"MPV",
  "Drivetrain":"FWD",
  "Fuel_Efficiency":14.5,
  "Location":"Jakarta"
}
```

Contoh Response

```json
{
    "predicted_price":19956.22
}
```

---

## Lisensi

Dataset berasal dari Kaggle dan digunakan hanya untuk keperluan akademik.