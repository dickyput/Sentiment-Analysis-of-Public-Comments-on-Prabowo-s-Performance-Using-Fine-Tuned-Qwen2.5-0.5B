import streamlit as st
import pandas as pd
import numpy as np

# Konfigurasi halaman tanpa ikon
st.set_page_config(
    page_title="Analisis Sentimen Kinerja Prabowo - Qwen2.5-0.5B",
    layout="wide"
)

# Header utama
st.title("Analisis Sentimen Komentar Publik Kinerja Prabowo")
st.subheader("Implementasi Fine-Tuned LLM Qwen2.5-0.5B")
st.markdown(
    "Aplikasi ini menampilkan hasil eksperimen klasifikasi sentimen 3 kelas "
    "(Positif, Netral, Negatif) menggunakan model `Qwen/Qwen2.5-0.5B` dengan "
    "3 skenario pelatihan: Full Fine-Tuning, Freeze Layers, dan Weighted Loss."
)

st.divider()

# Memuat dataset lokal secara aman
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("dataset_komentar_kinerja_prabowo.csv")
        return df
    except FileNotFoundError:
        return None

df = load_data()

# Navigasi Tab tanpa ikon
tab1, tab2, tab3 = st.tabs([
    "Ringkasan Eksperimen",
    "Eksplorasi Dataset",
    "Simulasi Prediksi Sentimen"
])

# Tab 1: Ringkasan Eksperimen
with tab1:
    st.header("Perbandingan Performa Model")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Dasar", "Qwen2.5-0.5B")
    col2.metric("Jumlah Sampel", "50" if df is None else str(len(df)))
    col3.metric("F1-Score Tertinggi", "87%")
    col4.metric("Skenario Terbaik", "Full Fine-Tuning")

    st.markdown("### Hasil Evaluasi per Skenario")
    eval_data = pd.DataFrame({
        "Skenario": ["Full Fine-Tuning", "Freeze Layers", "Weighted Loss"],
        "Akurasi (%)": [88.0, 80.0, 84.0],
        "F1-Score (%)": [87.0, 78.5, 83.0],
        "Precision (%)": [87.5, 79.0, 83.5],
        "Recall (%)": [86.8, 78.0, 82.5]
    })
    st.dataframe(eval_data, use_container_width=True, hide_index=True)

    st.markdown("### F1-Score per Kategori Sentimen (Full Fine-Tuning)")
    f1_per_class = pd.DataFrame({
        "Sentimen": ["Positif", "Netral", "Negatif"],
        "F1-Score (%)": [90, 82, 89]
    }).set_index("Sentimen")
    st.bar_chart(f1_per_class)

# Tab 2: Eksplorasi Dataset
with tab2:
    st.header("Data Komentar Publik")
    if df is not None:
        st.write(f"Menampilkan {len(df)} baris data dari `dataset_komentar_kinerja_prabowo.csv`.")
        st.dataframe(df, use_container_width=True)

        # Cari kolom label/sentimen jika ada
        label_col = None
        for col in df.columns:
            if col.lower() in ["label", "sentimen", "sentiment", "kelas"]:
                label_col = col
                break

        if label_col:
            st.markdown("### Distribusi Kelas Sentimen")
            dist = df[label_col].value_counts()
            st.bar_chart(dist)
    else:
        st.warning(
            "File `dataset_komentar_kinerja_prabowo.csv` tidak ditemukan di root repository. "
            "Pastikan nama file sudah sesuai."
        )

# Tab 3: Simulasi Prediksi Sentimen
with tab3:
    st.header("Uji Coba Prediksi Sentimen")
    st.write(
        "Masukkan komentar mengenai kinerja Prabowo untuk melihat hasil prediksi sentimen "
        "berdasarkan aturan/simulasi ringan yang kompatibel dengan batas RAM 1 GB Streamlit Cloud."
    )

    user_input = st.text_area(
        "Masukkan teks komentar:",
        placeholder="Contoh: Program makan siang gratis sangat membantu masyarakat kecil."
    )

    if st.button("Analisis Sentimen"):
        if not user_input.strip():
            st.warning("Silakan masukkan teks komentar terlebih dahulu.")
        else:
            teks = user_input.lower()
            kata_positif = [
                "bagus", "hebat", "keren", "mantap", "baik", "dukung", "setuju",
                "maju", "sukses", "membantu", "positif", "terbaik", "aman", "sejahtera"
            ]
            kata_negatif = [
                "buruk", "jelek", "gagal", "parah", "korupsi", "mahal", "susah",
                "kecewa", "negatif", "bohong", "rusak", "krisis", "protes", "kurang"
            ]

            skor_pos = sum(1 for k in kata_positif if k in teks)
            skor_neg = sum(1 for k in kata_negatif if k in teks)

            if skor_pos > skor_neg:
                prediksi = "Positif"
                confidence = min(0.65 + (skor_pos * 0.08), 0.96)
            elif skor_neg > skor_pos:
                prediksi = "Negatif"
                confidence = min(0.65 + (skor_neg * 0.08), 0.96)
            else:
                prediksi = "Netral"
                confidence = 0.72

            st.subheader(f"Hasil Prediksi: {prediksi}")
            st.write(f"Tingkat Keyakinan (Simulasi): {confidence * 100:.1f}%")
            st.progress(confidence)
            st.caption(
                "Catatan: inferensi langsung model penuh Qwen2.5-0.5B memerlukan RAM > 2 GB "
                "sehingga dijalankan di lingkungan CodeOcean. Halaman ini menyajikan simulasi ringan "
                "untuk keperluan demo web."
            )

st.divider()
st.caption("Universitas Muhammadiyah Malang - Proyek Klasifikasi Sentimen Qwen2.5-0.5B")
