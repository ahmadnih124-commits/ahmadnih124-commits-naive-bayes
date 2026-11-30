
from pathlib import Path
from itertools import product

import pandas as pd
import streamlit as st


# =====================================================
# KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Naive Bayes - Prediksi Investasi",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"

TARGET = "Investasi"

FEATURES = [
    "Umur",
    "Status",
    "Penghasilan",
    "Hutang Konsumtif"
]


# =====================================================
# FUNGSI MEMUAT DATASET
# =====================================================

@st.cache_data
def load_dataset(file_bytes=None):
    if file_bytes is not None:
        from io import BytesIO
        return pd.read_csv(BytesIO(file_bytes))

    return pd.read_csv(DATA_PATH)


# =====================================================
# CLASS NAIVE BAYES KATEGORIKAL
# =====================================================

class CategoricalNB:

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self.features = []
        self.categories = {}
        self.class_counts = {}
        self.total_data = 0
        self.priors = {}
        self.probabilities = {}

    def fit(self, X, y):

        self.features = list(X.columns)
        self.classes = list(pd.Series(y).dropna().unique())
        self.total_data = len(X)

        self.class_counts = {}
        self.priors = {}
        self.categories = {}
        self.probabilities = {}

        for feature in self.features:
            self.categories[feature] = list(
                X[feature].dropna().astype(str).unique()
            )

        for kelas in self.classes:

            jumlah_kelas = sum(y == kelas)

            self.class_counts[kelas] = jumlah_kelas

            self.priors[kelas] = (
                jumlah_kelas / self.total_data
            )

            self.probabilities[kelas] = {}

            for feature in self.features:

                self.probabilities[kelas][feature] = {}

                data_kelas = X[y == kelas][feature].astype(str)

                jumlah_kategori = len(self.categories[feature])

                for kategori in self.categories[feature]:

                    jumlah = sum(data_kelas == kategori)

                    penyebut = (
                        jumlah_kelas
                        + self.alpha * jumlah_kategori
                    )

                    pembilang = (
                        jumlah
                        + self.alpha
                    )

                    if penyebut == 0:
                        probabilitas = 0
                    else:
                        probabilitas = pembilang / penyebut

                    self.probabilities[kelas][feature][kategori] = (
                        probabilitas
                    )

        return self

    def predict_one(self, data):

        scores = {}

        for kelas in self.classes:

            skor = self.priors[kelas]

            for feature in self.features:

                nilai = str(data[feature])

                probabilitas = (
                    self.probabilities[kelas][feature].get(nilai, 0)
                )

                skor *= probabilitas

            scores[kelas] = skor

        total = sum(scores.values())

        if total == 0:
            posterior = {
                kelas: 0 for kelas in self.classes
            }
        else:
            posterior = {
                kelas: skor / total
                for kelas, skor in scores.items()
            }

        if total == 0:
            prediksi = None
        else:
            prediksi = max(scores, key=scores.get)

        return prediksi, posterior, scores


# =====================================================
# HEADER APLIKASI
# =====================================================

st.title("📊 Sistem Prediksi Investasi")
st.caption("Implementasi Algoritma Naive Bayes menggunakan Python dan Streamlit")

st.divider()


# =====================================================
# MEMUAT DATA
# =====================================================

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset CSV",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = load_dataset(uploaded_file.getvalue())
    else:
        df = load_dataset()

except FileNotFoundError:
    st.error(
        "File data.csv tidak ditemukan. "
        "Letakkan data.csv dalam folder yang sama dengan app.py "
        "atau upload melalui menu sebelah kiri."
    )
    st.stop()

except Exception as error:
    st.error(f"Gagal membaca dataset: {error}")
    st.stop()


# =====================================================
# VALIDASI DATASET
# =====================================================

required_columns = FEATURES + [TARGET]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "Kolom berikut tidak ditemukan dalam dataset: "
        + ", ".join(missing_columns)
    )
    st.write("Kolom yang tersedia:", list(df.columns))
    st.stop()

df = df[required_columns].copy()

df = df.dropna()

for column in required_columns:
    df[column] = df[column].astype(str).str.strip()

if df.empty:
    st.error("Dataset kosong atau tidak memiliki data yang valid.")
    st.stop()

if len(df[TARGET].unique()) < 2:
    st.error("Dataset harus memiliki minimal dua kelas target.")
    st.stop()


# =====================================================
# PARAMETER MODEL
# =====================================================

st.sidebar.header("Pengaturan Model")

alpha = st.sidebar.select_slider(
    "Nilai Laplace Smoothing (Alpha)",
    options=[0.0, 0.1, 0.5, 1.0],
    value=1.0
)

X = df[FEATURES]
y = df[TARGET]

model = CategoricalNB(alpha=alpha)
model.fit(X, y)

st.sidebar.divider()
st.sidebar.write(f"Jumlah data: **{len(df)}**")
st.sidebar.write(f"Jumlah kelas: **{len(model.classes)}**")
st.sidebar.write(f"Alpha: **{alpha}**")


# =====================================================
# TAB NAVIGASI
# =====================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📁 Dataset",
    "📊 Tabel Probabilitas",
    "🔮 Prediksi Data Uji",
    "🧮 Semua Kombinasi",
    "📚 Teori"
])


# =====================================================
# TAB 1: DATASET
# =====================================================

with tab1:

    st.header("Dataset Penelitian")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Data", len(df))
    col2.metric("Jumlah Atribut", len(FEATURES))
    col3.metric("Jumlah Kelas", len(model.classes))

    st.subheader("Data Training")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Distribusi Kelas Target")

    distribusi = (
        df[TARGET]
        .value_counts()
        .reset_index()
    )

    distribusi.columns = ["Kelas", "Jumlah Data"]

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(
            distribusi,
            use_container_width=True,
            hide_index=True
        )

    with col2:
        st.bar_chart(
            distribusi.set_index("Kelas")
        )

    st.subheader("Informasi Atribut")

    informasi = []

    for feature in FEATURES:
        informasi.append({
            "Atribut": feature,
            "Jumlah Kategori": df[feature].nunique(),
            "Kategori": ", ".join(
                df[feature].unique().tolist()
            )
        })

    st.dataframe(
        pd.DataFrame(informasi),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# TAB 2: TABEL PROBABILITAS
# =====================================================

with tab2:

    st.header("Perhitungan Probabilitas Naive Bayes")

    st.subheader("1. Probabilitas Prior")

    prior_data = []

    for kelas in model.classes:
        prior_data.append({
            "Kelas": kelas,
            "Jumlah Data": model.class_counts[kelas],
            "Probabilitas Prior": model.priors[kelas]
        })

    st.dataframe(
        pd.DataFrame(prior_data),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("2. Probabilitas Kondisional")

    for feature in FEATURES:

        st.markdown(f"**Atribut: {feature}**")

        rows = []

        for kategori in model.categories[feature]:

            row = {"Kategori": kategori}

            for kelas in model.classes:
                row[str(kelas)] = (
                    model.probabilities[kelas][feature][kategori]
                )

            rows.append(row)

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True
        )

    st.info(
        f"Perhitungan menggunakan Laplace Smoothing dengan alpha = {alpha}."
    )


# =====================================================
# TAB 3: PREDIKSI DATA UJI
# =====================================================

with tab3:

    st.header("Prediksi Data Baru")

    st.write(
        "Masukkan nilai setiap atribut untuk mengetahui hasil prediksi investasi."
    )

    with st.form("form_prediksi"):

        input_data = {}

        col1, col2 = st.columns(2)

        for index, feature in enumerate(FEATURES):

            pilihan = model.categories[feature]

            if index % 2 == 0:
                with col1:
                    input_data[feature] = st.selectbox(
                        feature,
                        pilihan,
                        key=f"input_{feature}"
                    )
            else:
                with col2:
                    input_data[feature] = st.selectbox(
                        feature,
                        pilihan,
                        key=f"input_{feature}"
                    )

        submit = st.form_submit_button(
            "Prediksi Sekarang",
            use_container_width=True
        )

    if submit:

        prediksi, posterior, scores = model.predict_one(input_data)

        st.divider()

        if prediksi is None:
            st.warning(
                "Probabilitas semua kelas bernilai nol. "
                "Coba gunakan alpha lebih besar."
            )
        else:
            st.success(f"Hasil Prediksi: {prediksi}")

        st.subheader("Data yang Dimasukkan")

        st.dataframe(
            pd.DataFrame([input_data]),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Hasil Perhitungan")

        hasil = []

        for kelas in model.classes:
            hasil.append({
                "Kelas": kelas,
                "Skor Naive Bayes": scores[kelas],
                "Probabilitas Posterior": posterior[kelas],
                "Persentase": posterior[kelas] * 100
            })

        st.dataframe(
            pd.DataFrame(hasil),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Visualisasi Probabilitas")

        chart_data = pd.DataFrame({
            "Kelas": list(posterior.keys()),
            "Probabilitas": list(posterior.values())
        })

        st.bar_chart(
            chart_data.set_index("Kelas")
        )


# =====================================================
# TAB 4: SEMUA KOMBINASI
# =====================================================

with tab4:

    st.header("Prediksi Semua Kombinasi Atribut")

    st.write(
        "Menampilkan prediksi dari seluruh kemungkinan kombinasi "
        "kategori pada setiap atribut."
    )

    total_kombinasi = 1

    for feature in FEATURES:
        total_kombinasi *= len(model.categories[feature])

    st.metric("Total Kombinasi", total_kombinasi)

    if total_kombinasi > 10000:

        st.warning(
            "Jumlah kombinasi terlalu banyak untuk ditampilkan sekaligus."
        )

    else:

        if st.button(
            "Hitung Semua Kombinasi",
            use_container_width=True
        ):

            hasil_kombinasi = []

            semua_kategori = [
                model.categories[feature]
                for feature in FEATURES
            ]

            for kombinasi in product(*semua_kategori):

                data_uji = dict(
                    zip(FEATURES, kombinasi)
                )

                prediksi, posterior, scores = (
                    model.predict_one(data_uji)
                )

                row = data_uji.copy()

                row["Prediksi"] = (
                    prediksi if prediksi is not None else "Tidak dapat ditentukan"
                )

                for kelas in model.classes:
                    row[f"Probabilitas {kelas}"] = (
                        posterior[kelas]
                    )

                hasil_kombinasi.append(row)

            hasil_df = pd.DataFrame(hasil_kombinasi)

            st.success(
                f"Berhasil menghitung {len(hasil_df)} kombinasi."
            )

            st.dataframe(
                hasil_df,
                use_container_width=True,
                hide_index=True
            )

            csv = hasil_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Hasil CSV",
                data=csv,
                file_name="hasil_prediksi_naive_bayes.csv",
                mime="text/csv"
            )


# =====================================================
# TAB 5: TEORI
# =====================================================

with tab5:

    st.header("Teori Algoritma Naive Bayes")

    st.subheader("1. Pengertian Naive Bayes")

    st.write(
        """
        Naive Bayes merupakan algoritma klasifikasi yang menggunakan
        prinsip probabilitas dan Teorema Bayes untuk memprediksi
        suatu kelas berdasarkan data yang tersedia.

        Algoritma ini disebut naive karena mengasumsikan bahwa
        setiap atribut bersifat independen atau tidak saling
        bergantung terhadap atribut lainnya.
        """
    )

    st.subheader("2. Rumus Teorema Bayes")

    st.latex(
        r"P(C|X) = \frac{P(X|C)P(C)}{P(X)}"
    )

    st.write("Keterangan:")

    st.markdown("""
    - P(C|X): Probabilitas kelas berdasarkan data.
    - P(X|C): Probabilitas data terhadap kelas.
    - P(C): Probabilitas awal kelas.
    - P(X): Probabilitas data.
    """)

    st.subheader("3. Probabilitas Prior")

    st.latex(
        r"P(C) = \frac{N_C}{N}"
    )

    st.write(
        "Probabilitas prior adalah peluang suatu kelas sebelum "
        "mempertimbangkan atribut data."
    )

    st.subheader("4. Probabilitas Kondisional")

    st.latex(
        r"P(x_i|C) = \frac{N_{x_i,C}}{N_C}"
    )

    st.write(
        "Probabilitas kondisional menunjukkan peluang suatu nilai "
        "atribut muncul pada kelas tertentu."
    )

    st.subheader("5. Laplace Smoothing")

    st.write(
        "Laplace Smoothing digunakan untuk mengatasi probabilitas "
        "bernilai nol ketika suatu kategori tidak ditemukan pada "
        "kelas tertentu."
    )

    st.latex(
        r"P(x_i|C) = \frac{N_{x_i,C}+\alpha}{N_C+\alpha k}"
    )

    st.write("Keterangan:")

    st.markdown("""
    - N(xᵢ,C): Jumlah kemunculan kategori pada kelas.
    - N(C): Jumlah seluruh data pada kelas.
    - α: Nilai smoothing.
    - k: Jumlah kategori pada atribut.
    """)

    st.subheader("6. Tahapan Algoritma")

    st.markdown("""
    1. Memasukkan dataset.
    2. Menentukan atribut dan kelas target.
    3. Menghitung probabilitas prior.
    4. Menghitung probabilitas kondisional.
    5. Memasukkan data yang akan diprediksi.
    6. Menghitung probabilitas setiap kelas.
    7. Menentukan kelas dengan probabilitas tertinggi.
    """)

    st.subheader("7. Kesimpulan")

    st.write(
        """
        Algoritma Naive Bayes dapat digunakan untuk melakukan
        klasifikasi data berdasarkan perhitungan probabilitas.
        Pada aplikasi ini, Naive Bayes digunakan untuk memprediksi
        kelas Investasi berdasarkan atribut Umur, Status,
        Penghasilan, dan Hutang Konsumtif.
        """
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Aplikasi Klasifikasi Naive Bayes | Python & Streamlit"
)
s
