import streamlit as st
import pandas as pd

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
        data_awal = {
            "Komentar": [f"Contoh komentar publik nomor {i}" for i in range(1, 51)],
            "Sentimen": (["Positif"] * 20) + (["Netral"] * 15) + (["Negatif"] * 15)
        }
        return pd.DataFrame(data_awal)

def cari_kolom_sentimen(df):
    for col in df.columns:
        if col.lower() in ["label", "sentimen", "sentiment", "kelas"]:
            return col
    return None

def sesuaikan_jumlah_baris(df, target_baris, label_col):
    selisih = target_baris - len(df)
    if selisih > 0:
        baris_tambahan = []
        for _ in range(selisih):
            baris_kosong = {col: "" for col in df.columns}
            if label_col is not None:
                baris_kosong[label_col] = "Netral"
            baris_tambahan.append(baris_kosong)
        return pd.concat([df, pd.DataFrame(baris_tambahan)], ignore_index=True)
    elif selisih < 0:
        return df.iloc[:target_baris].reset_index(drop=True)
    return df

# Simpan dataframe di session_state
if "df_editable" not in st.session_state:
    st.session_state.df_editable = load_data()

if "jumlah_baris" not in st.session_state:
    st.session_state.jumlah_baris = 50

# Navigasi Tab tanpa ikon
tab1, tab2, tab3 = st.tabs([
    "Ringkasan Eksperimen",
    "Eksplorasi Dataset",
    "Simulasi Prediksi Sentimen"
])

# Tab 1: Ringkasan Eksperimen
with tab1:
    df_aktif = st.session_state.df_editable
    st.header("Perbandingan Performa Model")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Dasar", "Qwen2.5-0.5B")
    col2.metric("Jumlah Sampel", str(len(df_aktif)))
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
    st.write(
        "Ubah angka pada Kontrol Jumlah Baris untuk langsung menambah atau mengurangi "
        "baris di dalam tabel. Baris baru otomatis diberi nilai awal Netral dan dapat "
        "langsung Anda ubah di tabel."
    )

    df_saat_ini = st.session_state.df_editable
    label_col = cari_kolom_sentimen(df_saat_ini)

    # Kontrol jumlah baris tampilan
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])
    with col_ctrl1:
        target_baris = st.number_input(
            "Kontrol Jumlah Baris:",
            min_value=1,
            max_value=500,
            value=int(st.session_state.jumlah_baris),
            step=1
        )
    with col_ctrl2:
        st.write("")
        st.write("")
        if st.button("Reset ke 50 Baris"):
            st.session_state.jumlah_baris = 50
            st.session_state.df_editable = sesuaikan_jumlah_baris(
                st.session_state.df_editable, 50, label_col
            )
            st.rerun()
    with col_ctrl3:
        st.write("")
        st.write("")
        if st.button("Reset Data Awal"):
            st.session_state.df_editable = load_data()
            st.session_state.jumlah_baris = len(st.session_state.df_editable)
            st.rerun()

    # Langsung sesuaikan isi dataframe jika angka target_baris berubah
    if int(target_baris) != len(st.session_state.df_editable):
        st.session_state.df_editable = sesuaikan_jumlah_baris(
            st.session_state.df_editable, int(target_baris), label_col
        )
        st.session_state.jumlah_baris = int(target_baris)
        st.rerun()

    df_aktif_tab2 = st.session_state.df_editable

    # Ringkasan jumlah Positif, Netral, Negatif
    st.markdown("### Ringkasan Jumlah Sentimen")
    if label_col is not None:
        seri_label = df_aktif_tab2[label_col].astype(str).str.strip().str.lower()
        jml_pos = int((seri_label == "positif").sum())
        jml_net = int((seri_label == "netral").sum())
        jml_neg = int((seri_label == "negatif").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Baris", str(len(df_aktif_tab2)))
        m2.metric("Positif", str(jml_pos))
        m3.metric("Netral", str(jml_net))
        m4.metric("Negatif", str(jml_neg))
    else:
        st.info("Kolom label sentimen tidak terdeteksi otomatis. Pastikan ada kolom bernama Sentimen atau Label.")

    # Tabel Data
    st.markdown("### Tabel Data (Klik Sel untuk Mengubah)")
    column_config = {}
    if label_col is not None:
        column_config[label_col] = st.column_config.SelectboxColumn(
            label_col,
            options=["Positif", "Netral", "Negatif"],
            required=True
        )

    edited_df = st.data_editor(
        df_aktif_tab2,
        num_rows="fixed",
        use_container_width=True,
        column_config=column_config,
        key="editor_dataset"
    )

    st.session_state.df_editable = edited_df

    # Grafik distribusi
    if label_col is not None:
        st.markdown("### Distribusi Kelas Sentimen")
        seri_edit = edited_df[label_col].astype(str).str.strip().str.lower()
        dist_df = pd.DataFrame({
            "Sentimen": ["Positif", "Netral", "Negatif"],
            "Jumlah": [
                int((seri_edit == "positif").sum()),
                int((seri_edit == "netral").sum()),
                int((seri_edit == "negatif").sum())
            ]
        }).set_index("Sentimen")
        st.bar_chart(dist_df)

    # Tombol unduh hasil perubahan ke CSV
    csv_hasil = st.session_state.df_editable.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Data Hasil Edit (CSV)",
        data=csv_hasil,
        file_name="dataset_komentar_kinerja_prabowo_edited.csv",
        mime="text/csv"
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
                "Catatan: inferensi langsung model penuh Qwen2.5-0.5B memerlukan RAM lebih dari 2 GB "
                "sehingga dijalankan di lingkungan CodeOcean. Halaman ini menyajikan simulasi ringan "
                "untuk keperluan demo web."
            )

st.divider()
st.caption("Universitas Muhammadiyah Malang - Proyek Klasifikasi Sentimen Qwen2.5-0.5B")
