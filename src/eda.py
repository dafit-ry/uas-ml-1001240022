import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =====================
# Load Dataset
# =====================
df = pd.read_csv("data/used_car.csv")

# Membuat folder reports jika belum ada
os.makedirs("reports", exist_ok=True)

print("="*50)
print("DESCRIBE")
print("="*50)
print(df.describe(include="all"))

print("\nJumlah Missing Value")
print(df.isna().sum())

print("\nJumlah Data Duplikat")
print(df.duplicated().sum())

# =====================
# Grafik 1
# Distribusi Harga
# =====================
plt.figure(figsize=(8,5))
sns.histplot(df["Selling_Price"], bins=30)
plt.title("Distribusi Selling Price")
plt.tight_layout()
plt.savefig("reports/distribusi_harga.png")
plt.close()

# =====================
# Grafik 2
# Missing Value
# =====================
missing = df.isna().sum()

plt.figure(figsize=(10,5))
missing.sort_values(ascending=False).plot(kind="bar")
plt.title("Jumlah Missing Value")
plt.tight_layout()
plt.savefig("reports/missing_value.png")
plt.close()

# =====================
# Grafik 3
# Korelasi
# =====================
numeric = df.select_dtypes(include=["int64","float64"])

plt.figure(figsize=(10,8))
sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("reports/heatmap.png")
plt.close()

# =====================
# Grafik 4
# Year vs Selling Price
# =====================
plt.figure(figsize=(8,5))
sns.scatterplot(data=df,
                x="Year",
                y="Selling_Price")

plt.title("Year vs Selling Price")
plt.tight_layout()
plt.savefig("reports/year_vs_price.png")
plt.close()

# =====================
# Grafik 5
# Transmission vs Selling Price
# =====================
plt.figure(figsize=(8,5))
sns.boxplot(data=df, x="Transmission", y="Selling_Price")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("reports/transmission_vs_price.png")
plt.close()

print("\nEDA selesai.")
print("Semua grafik tersimpan di folder reports/")