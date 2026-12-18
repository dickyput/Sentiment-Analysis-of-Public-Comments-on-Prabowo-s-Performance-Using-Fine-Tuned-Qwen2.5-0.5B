import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Konfigurasi Halaman
st.set_page_config(
    page_title="Analisis Sentimen Kinerja Prabowo",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Analisis Sentimen Komentar Publik Kinerja Prabowo")
st.markdown(
    "Aplikasi demo interaktif pendamping eksperimen **Fine-Tuning Qwen/Qwen2.5-0.5B** "
    "yang dipublikasikan di **CodeOcean** (Universitas Muhammadiyah Malang)."
)

# Data Hasil Eksperimen Asli dari CodeOcean
RESULTS_DATA = pd.DataFrame([
    {"Scenario": "Skenario 1 - Full Fine-Tuning", "Test Loss": 1.7687, "Accuracy (%)": 50.00, "F1 Macro (%)": 38.89},
    {"Scenario": "Skenario 2 - Freeze Layers", "Test Loss": 1.5990, "Accuracy (%)": 0.00, "F1 Macro (%)": 0.00},
    {"Scenario": "Skenario 3 - Weighted Loss", "Test Loss": 1.3060, "Accuracy (%)": 50.00, "F1 Macro (%)": 41.27},
])

# Load Dataset & Latih Model Ringan untuk Demo Real-Time (Aman RAM 1 GB)
@st.cache_resource
def load_data_and_model():
    csv_path = "dataset_komentar_kinerja_prabowo.csv"
    if not os.path.exists(csv_path):
        return None, None

    df = pd.read_csv(csv_path)
    text_col = [c for c in df.columns if "komentar" in c.lower() or "text" in c.lower()][0]
    label_col = [c for c in df.columns if "sentimen" in c.lower() or "label" in c.lower()][0]

    df = df[[text_col, label_col]].dropna().copy()
    df.columns = ["text", "label"]
    df["label"] = df["label"].astype(str).str.strip().str.capitalize()
    df = df[df["label"].isin(["Negatif", "Netral", "Positif"])].copy()

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(df["text"], df["label"])
    return df, pipe

df, model = load_data_and_model()

# Tab Navigasi
tab1, tab2, tab3 = st.tabs(["🔮 Demo Prediksi", "📈 Hasil Eksperimen CodeOcean", "📂 Eksplorasi Dataset"])

with tab1:
    st.subheader("Coba Prediksi Sentimen Komentar")
    st.info(
        "💡 **Catatan Teknis:** Untuk menghindari *Out of Memory* pada batas RAM 1 GB Streamlit Cloud gratis, "
        "demo *real-time* di bawah menggunakan model ringan **TF-IDF + Logistic Regression** yang dilatih dari dataset 50 komentar. "
        "Eksperimen utama **Qwen2.5-0.5B** tersedia penuh di CodeOcean."
    )

    user_input = st.text_area(
        "Masukkan komentar publik di sini:",
        placeholder="Contoh: Program makan siang gratis sangat membantu masyarakat!",
        height=110,
    )

    if st.button("Analisis Sentimen", type="primary"):
        if model is None:
            st.error("File `dataset_komentar_kinerja_prabowo.csv` tidak ditemukan di repository.")
        elif user_input.strip() == "":
            st.warning("Mohon masukkan teks komentar terlebih dahulu.")
        else:
            pred = model.predict([user_input])[0]
            probs = model.predict_proba([user_input])[0]
            classes = model.classes_

            color_map = {"Positif": "success", "Netral": "info", "Negatif": "error"}
            emoji_map = {"Positif": "😊", "Netral": "😐", "Negatif": "😠"}

            getattr(st, color_map.get(pred, "info"))(f"### Hasil Prediksi: {emoji_map.get(pred, '')} **{pred}**")

            st.write("**Probabilitas per Kelas:**")
            prob_df = pd.DataFrame({"Kelas": classes, "Probabilitas (%)": (probs * 100).round(2)})
            st.bar_chart(prob_df.set_index("Kelas"))

with tab2:
    st.subheader("Perbandingan 3 Skenario Fine-Tuning Qwen/Qwen2.5-0.5B")
    st.dataframe(RESULTS_DATA, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    RESULTS_DATA.set_index("Scenario")[["Accuracy (%)", "F1 Macro (%)"]].plot(kind="bar", ax=ax)
    ax.set_ylabel("Skor (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Accuracy & F1-Macro per Skenario (CodeOcean)")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    st.pyplot(fig)

    st.success(
        "🏆 **Skenario Terbaik:** **Skenario 3 - Weighted Loss** dengan **Accuracy 50.0%**, "
        "**F1-Macro 41.27%**, dan **Test Loss terendah (1.3060)**."
    )

with tab3:
    st.subheader("Dataset Komentar Kinerja Prabowo (50 Baris)")
    if df is not None:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.dataframe(df, use_container_width=True, height=320)
        with col2:
            st.write("**Distribusi Sentimen:**")
            st.bar_chart(df["label"].value_counts())
    else:
        st.error("Dataset belum diunggah ke repository.")
