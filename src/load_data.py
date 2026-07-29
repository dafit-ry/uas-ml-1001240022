import pandas as pd

# Ganti jika nama file berbeda
DATA_PATH = "data/used_car.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 50)
print("INFORMASI DATASET")
print("=" * 50)

print(f"Jumlah Baris : {df.shape[0]}")
print(f"Jumlah Kolom : {df.shape[1]}")

print("\nTipe Data:")
print(df.dtypes)

print("\nJumlah Missing Value:")
print(df.isna().sum())

print("\n5 Data Pertama:")
print(df.head())