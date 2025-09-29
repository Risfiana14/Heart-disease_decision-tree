# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Heart Disease - Decision Tree", layout="wide")

# --- SIDEBAR: data upload & settings ---
st.sidebar.title("Pengaturan & Data")
use_example = st.sidebar.checkbox("Gunakan dataset default (heart.csv)", value=True)
uploaded_file = st.sidebar.file_uploader("Atau upload file CSV", type=["csv"])

if use_example and uploaded_file is None:
    DATA_PATH = "heart.csv"   # pakai dataset default di folder yg sama
    df = pd.read_csv(DATA_PATH)
elif uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    st.sidebar.warning("Silakan pilih dataset.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.write("**Model settings**")
criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy"], index=1)
test_size = st.sidebar.slider("Test set (%)", 10, 50, 20) / 100.0
max_depth = st.sidebar.number_input("Max depth (0 = None)", min_value=0, value=0)
random_state = st.sidebar.number_input("Random state", min_value=0, value=42)

# --- MAIN: overview ---
st.title("🫀 Deteksi Penyakit Jantung — Decision Tree")
col1, col2 = st.columns([2,1])
with col1:
    st.header("Preview dataset")
    st.dataframe(df.head(10))
    st.write("Shape:", df.shape)

with col2:
    st.header("Distribusi target")
    fig, ax = plt.subplots(figsize=(4,3))
    sns.countplot(x="target", data=df, ax=ax)
    ax.set_xlabel("Target (0 = Tidak, 1 = Ya)")
    st.pyplot(fig)

st.markdown("---")

# --- TRAINING ---
st.header("Training Model")
X = df.drop("target", axis=1)
y = df["target"]

if st.button("Train model sekarang"):
    # handle max_depth
    md = None if max_depth == 0 else int(max_depth)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state)
    )
    model = DecisionTreeClassifier(criterion=criterion, max_depth=md, random_state=int(random_state))
    model.fit(X_train, y_train)

    # metrics
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.success(f"✅ Model berhasil dilatih. Akurasi test set: {acc:.4f}")

    # classification report as table
    st.subheader("Classification report")
    cr_dict = classification_report(y_test, y_pred, output_dict=True)
    cr_df = pd.DataFrame(cr_dict).transpose()
    st.dataframe(cr_df)

    # confusion matrix
    st.subheader("Confusion matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig2, ax2 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    st.pyplot(fig2)

    # aturan pohon
    st.subheader("Aturan pohon (text)")
    rules = export_text(model, feature_names=list(X.columns))
    st.code(rules, language="text")

    # visualisasi pohon
    st.subheader("Visualisasi pohon")
    fig3 = plt.figure(figsize=(14,8))
    plot_tree(model, feature_names=X.columns, class_names=["0","1"], filled=True, fontsize=8)
    st.pyplot(fig3)

    # feature importance
    st.subheader("Feature importance")
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=True)
    fig4, ax4 = plt.subplots(figsize=(6,6))
    feat_imp.plot(kind='barh', ax=ax4)
    ax4.set_xlabel("Importance")
    st.pyplot(fig4)

    # simpan model ke session
    st.session_state["model"] = model
    st.session_state["X_columns"] = X.columns.tolist()
else:
    st.info("Tekan tombol **Train model sekarang** untuk melatih model.")

st.markdown("---")

# --- PREDICTION FORM ---
st.header("Prediksi pasien baru")
if "model" in st.session_state:
    model = st.session_state["model"]
    cols = st.session_state["X_columns"]

    with st.form("predict_form"):
        inputs = {}
        for c in cols:
            if str(df[c].dtype).startswith("int"):
                inputs[c] = st.number_input(f"{c}", int(df[c].min()), int(df[c].max()), int(df[c].median()))
            else:
                inputs[c] = st.number_input(f"{c}", float(df[c].min()), float(df[c].max()), float(df[c].median()))

        submitted = st.form_submit_button("Prediksi")
        if submitted:
            new_sample = pd.DataFrame([inputs])[cols].astype(float)
            pred = model.predict(new_sample)[0]
            prob = model.predict_proba(new_sample)[0]
            st.success(
                f"Hasil prediksi: {pred} → "
                + ("🫀 Ada penyakit jantung" if pred==1 else "✅ Tidak ada penyakit jantung")
            )
            st.write(f"Probabilitas prediksi: {prob}")
else:
    st.info("Latih model terlebih dahulu sebelum melakukan prediksi.")
