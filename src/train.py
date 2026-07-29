import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge

from sklearn.ensemble import RandomForestRegressor

# ===================================
# Load Dataset
# ===================================

df = pd.read_csv("data/used_car.csv")

TARGET = "Selling_Price"

X = df.drop(columns=[TARGET])
y = df[TARGET]

# ===================================
# Split Data
# ===================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ===================================
# Kolom Numerik & Kategorikal
# ===================================

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X_train.select_dtypes(
    include=["object", "string"]
).columns

# ===================================
# Preprocessing
# ===================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ===================================
# Model
# ===================================

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Random Forest": RandomForestRegressor(
        random_state=42
    )
}

results = {}

best_pipeline = None
best_score = float("-inf")

print("=" * 60)

for name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    mean_score = scores.mean()

    results[name] = {
        "Mean R2": mean_score,
        "Std": scores.std()
    }

    print(name)
    print("Mean :", mean_score)
    print("Std  :", scores.std())
    print()

    if mean_score > best_score:
        best_score = mean_score
        best_pipeline = pipeline

# ===================================
# Train Best Model
# ===================================

best_pipeline.fit(X_train, y_train)

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_pipeline,
    "models/model.joblib"
)

metadata = {
    "target": TARGET,
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "best_r2": best_score
}

with open(
    "models/metadata.json",
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )

print("=" * 60)
print("Training selesai")
print("Model disimpan")