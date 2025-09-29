import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# 1. Import Library
print("1. Import Library -> Selesai")

# 2. Menampilkan semua data
df = pd.read_csv("heart.csv")
print("\n2. Menampilkan semua data")
print(df.head())   # tampilkan 5 baris pertama
print("Shape data:", df.shape)

# 3. Grouping (contoh: jumlah target 0 dan 1)
print("\n3. Grouping berdasarkan target")
print(df.groupby("target").size())

# 4. Training dan Testing
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n4. Training dan Testing")
print("Data train:", X_train.shape)
print("Data test:", X_test.shape)

# 5. Decision Tree
print("\n5. Decision Tree (struktur pohon)")
model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)
from sklearn.tree import export_text
tree_rules = export_text(model, feature_names=list(X.columns))
print(tree_rules)


# 6. Prediksi Akurasi
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("\n6. Prediksi Akurasi")
print("Akurasi:", acc)

# 7. Classification Report
print("\n7. Classification Report")
print(classification_report(y_test, y_pred))

# 8. Visualisasi Decision Tree
print("\n8. Visualisasi Decision Tree")
plt.figure(figsize=(15,10))
plot_tree(model, feature_names=X.columns, class_names=["0","1"], filled=True)
plt.show()

# 9. Klasifikasi / Prediksi Input
print("\n9. Klasifikasi / Prediksi Input")
print("Masukkan data pasien untuk prediksi:")

# Input interaktif dari user
data = {}
data["age"] = int(input("Umur: "))
data["sex"] = int(input("Jenis kelamin (1=Pria, 0=Wanita): "))
data["cp"] = int(input("Chest pain type (0-3): "))
data["trestbps"] = int(input("Resting blood pressure: "))
data["chol"] = int(input("Cholesterol: "))
data["fbs"] = int(input("Fasting blood sugar (1=Ya,0=Tidak): "))
data["restecg"] = int(input("Resting ECG (0-2): "))
data["thalach"] = int(input("Max heart rate: "))
data["exang"] = int(input("Exercise angina (1=Ya,0=Tidak): "))
data["oldpeak"] = float(input("Oldpeak: "))
data["slope"] = int(input("Slope (0-2): "))
data["ca"] = int(input("CA (0-4): "))
data["thal"] = int(input("Thal (0-3): "))

new_sample = pd.DataFrame([data])   # jadi DataFrame dengan nama kolom
pred_new = model.predict(new_sample)[0]

print("\nHasil prediksi untuk input anda:", pred_new,
      "=> Ada penyakit jantung" if pred_new==1 else "=> Tidak ada penyakit jantung")