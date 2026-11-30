
from pathlib import Path
from itertools import product
from io import BytesIO

import pandas as pd
import streamlit as st


# ==================================================
# KONFIGURASI
# ==================================================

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


# ==================================================
# MEMUAT DATASET
# ==================================================

@st.cache_data
def load_dataset(file_bytes=None):
    if file_bytes is not None:
        return pd.read_csv(BytesIO(file_bytes))

    return pd.read_csv(DATA_PATH)


# ==================================================
# ALGORITMA NAIVE BAYES
# ==================================================

class CategoricalNB:

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self.features = []
        self.categories = {}
        self.class_counts = {}
        self.priors = {}
        self.probabilities = {}
        self.total_data = 0

    def fit(self, X, y):

        self.features = list(X.columns)
        self.classes = list(pd.Series(y).unique())
        self.total_data = len(X)

        for feature in self.features:
            self.categories[feature] = list(
                X[feature].astype(str).unique()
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

                data_kelas = X.loc[
                    y == kelas, feature
                ].astype(str)

                jumlah_kategori = len(
                    self.categories[feature]
                )

                for kategori in self.categories[feature]:

                    jumlah = sum(
                        data_kelas == kategori
                    )

                    pembilang = jumlah + self.alpha
                    penyebut = (
                        jumlah_kelas
                        + self.alpha * jumlah_kategori
                    )

                    probabilitas = (
                        pembilang / penyebut
                        if penyebut > 0
                        else 0
                    )

                    self.probabilities[kelas][feature][
                        kategori
                    ] = probabilitas

        return self

    def predict_one(self, data):

        scores = {}

        for kelas in self.classes:

            skor = self.priors[kelas]

            for feature in self.features:

                nilai = str(data[feature])

                probabilitas = (
                    self.probabilities[kelas][feature].get(
                        nilai, 0
                    )
                )

                skor *= probabilitas

            scores[kelas] = skor

        total = sum(scores.values())

        if total == 0:
            posterior = {
                kelas: 0 for kelas in self.classes
            }
            prediksi = None
        else:
            posterior = {
                kelas: skor / total
                for kelas, skor in scores.items()
            }
            prediksi = max(scores, key=scores.get)

        return prediksi, posterior, scores


# ==================================================
# HEADER
# ==================================================

st.title("📊 Sistem Prediksi Investasi")
st.write(
    "Implementasi Algoritma Naive Bayes menggunakan Python dan Streamlit."
)

st.divider()


# ==================================================
# UPLOAD DATASET
# ==================================================

st.sidebar.header("Dataset")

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
        "Pastikan data.csv satu folder dengan app.py "
        "atau upload melalui sidebar."
    )
    st.stop()

except Exception as error:
    st.error(f"Gagal membaca dataset: {error}")
    st.stop()


# ==================================================
# VALIDASI DATA
# ==================================================

required_columns = FEATURES + [TARGET]

missing_columns = [
    kolom for kolom in required_columns
    if kolom not in df.columns
]

if missing_columns:
    st.error(
        "Kolom dataset tidak sesuai. Kolom yang belum ditemukan: "
        + ", ".join(missing_columns)
    )
    st.write("Kolom tersedia:", list(df.columns))
    st.stop()

df = df[required_columns].copy()
df = df.dropna()

for kolom in required_columns:
    df[kolom] = df[kolom].astype(str).str.strip()

if df.empty:
    st.error("Dataset tidak memiliki data yang valid.")
    st.stop()

if df[TARGET].nunique() < 2:
    st.error("Target harus memiliki minimal dua kelas.")
    st.stop()


# ==================================================
# MODEL
# ==================================================

st.sidebar.header("Pengaturan Model")

alpha = st.sidebar.selectbox(
    "Laplace Smoothing",
    [0.0, 0.1, 0.5, 1.0],
    index=3
)

X = df[FEATURES]
y = df[TARGET]

model = CategoricalNB(alpha=alpha)
model.fit(X, y)

st.sidebar.write(f"Jumlah data: {len(df)}")
st.sidebar.write(f"Jumlah kelas: {len(model.classes)}")


# ==================================================
# NAVIGASI TAB
# ==================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📁 Dataset",
    "📊 Probabilitas",
    "🔮 Prediksi",
    "🧮 Kombinasi",
    "📚 Teori"
])


# ==================================================
# TAB 1 - DATASET
# ==================================================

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

    st.subheader("Distribusi Kelas")

    distribusi = df[TARGET].value_counts()

    st.bar_chart(distribusi)

    st.subheader("Informasi Atribut")

    informasi = []

    for feature in FEATURES:
        informasi.append({
            "Atribut": feature,
            "Jumlah Kategori": df[feature].nunique(),
            "Kategori": ", ".join(
                df[feature].unique()
            )
        })

    st.dataframe(
        pd.DataFrame(informasi),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# TAB 2 - PROBABILITAS
# ==================================================

with tab2:

    st.header("Tabel Probabilitas Naive Bayes")

    st.subheader("Probabilitas Prior")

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

    st.subheader("Probabilitas Kondisional")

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
        f"Laplace Smoothing menggunakan alpha = {alpha}"
    )


# ==================================================
# TAB 3 - PREDIKSI
# ==================================================

with tab3:

    st.header("Prediksi Data Baru")

    st.write(
        "Masukkan nilai atribut untuk melakukan prediksi investasi."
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
                        pilihan
                    )
            else:
                with col2:
                    input_data[feature] = st.selectbox(
                        feature,
                        pilihan
                    )

        submit = st.form_submit_button(
            "Prediksi Sekarang",
            use_container_width=True
        )

    if submit:

        prediksi, posterior, scores = (
            model.predict_one(input_data)
        )

        st.divider()

        if prediksi is None:
            st.warning(
                "Prediksi tidak dapat ditentukan karena "
                "seluruh skor probabilitas bernilai nol."
            )
        else:
            st.success(
                f"Hasil Prediksi Investasi: {prediksi}"
            )

        st.subheader("Data Input")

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
                "Skor": scores[kelas],
                "Probabilitas": posterior[kelas],
                "Persentase": posterior[kelas] * 100
            })

        st.dataframe(
            pd.DataFrame(hasil),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Grafik Probabilitas")

        chart = pd.DataFrame({
            "Kelas": list(posterior.keys()),
            "Probabilitas": list(posterior.values())
        })

        st.bar_chart(
            chart.set_index("Kelas")
        )


# ==================================================
# TAB 4 - SEMUA KOMBINASI
# ==================================================

with tab4:

    st.header("Prediksi Semua Kombinasi")

    st.write(
        "Menghitung seluruh kemungkinan kombinasi kategori atribut."
    )

    total_kombinasi = 1

    for feature in FEATURES:
        total_kombinasi *= len(
            model.categories[feature]
        )

    st.metric("Total Kombinasi", total_kombinasi)

    if total_kombinasi > 10000:

        st.warning(
            "Jumlah kombinasi terlalu besar untuk ditampilkan sekaligus."
        )

    elif st.button(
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
                prediksi
                if prediksi is not None
                else "Tidak dapat ditentukan"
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

        csv = hasil_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Hasil CSV",
            data=csv,
            file_name="hasil_prediksi_naive_bayes.csv",
            mime="text/csv"
        )


# ==================================================
# TAB 5 - TEORI
# ==================================================

with tab5:

    st.header("Teori Algoritma Naive Bayes")

    st.subheader("1. Pengertian")

    st.write(
        """
        Naive Bayes adalah algoritma klasifikasi yang menggunakan
        Teorema Bayes berdasarkan perhitungan probabilitas.
        Algoritma ini digunakan untuk memprediksi suatu kelas
        berdasarkan atribut yang terdapat dalam dataset.
        """
    )

    st.subheader("2. Teorema Bayes")

    st.latex(
        r"P(C|X) = \frac{P(X|C)P(C)}{P(X)}"
    )

    st.write("""
    Keterangan:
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
        "Probabilitas prior adalah peluang suatu kelas "
        "sebelum mempertimbangkan atribut."
    )

    st.subheader("4. Probabilitas Kondisional")

    st.latex(
        r"P(x_i|C) = \frac{N_{x_i,C}}{N_C}"
    )

    st.write(
        "Probabilitas kondisional menunjukkan peluang "
        "suatu nilai atribut muncul pada kelas tertentu."
    )

    st.subheader("5. Laplace Smoothing")

    st.write(
        "Laplace Smoothing digunakan untuk menghindari "
        "probabilitas nol ketika suatu kategori tidak "
        "ditemukan pada kelas tertentu."
    )

    st.latex(
        r"P(x_i|C) = \frac{N_{x_i,C}+\alpha}{N_C+\alpha k}"
    )

    st.write("""
    Keterangan:
    - N(xᵢ,C): Jumlah kategori pada kelas.
    - N(C): Jumlah data pada kelas.
    - Alpha: Nilai smoothing.
    - k: Jumlah kategori atribut.
    """)

    st.subheader("6. Tahapan Algoritma")

    st.markdown("""
    1. Memasukkan dataset.
    2. Menentukan atribut dan kelas target.
    3. Menghitung probabilitas prior.
    4. Menghitung probabilitas kondisional.
    5. Memasukkan data uji.
    6. Menghitung probabilitas setiap kelas.
    7. Menentukan kelas dengan probabilitas tertinggi.
    """)

    st.subheader("7. Kesimpulan")

    st.write(
        """
        Algoritma Naive Bayes dapat digunakan untuk melakukan
        klasifikasi berdasarkan probabilitas. Dalam aplikasi ini,
        algoritma digunakan untuk memprediksi kelas Investasi
        berdasarkan atribut Umur, Status, Penghasilan,
        dan Hutang Konsumtif.
        """
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Aplikasi Naive Bayes | Python dan Streamlit"
)
