
from pathlib import Path
from io import BytesIO
from itertools import product

import pandas as pd
import streamlit as st


# ==================================================
# KONFIGURASI
# ==================================================

st.set_page_config(
    page_title="Naive Bayes Classifier",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# MEMBACA FILE CSV DAN EXCEL
# ==================================================

@st.cache_data
def read_file(file_bytes, file_name):

    if file_name.lower().endswith(".csv"):
        return {"Data": pd.read_csv(BytesIO(file_bytes))}

    elif file_name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(
            BytesIO(file_bytes),
            sheet_name=None
        )

    raise ValueError("Format file tidak didukung.")


# ==================================================
# ALGORITMA NAIVE BAYES KATEGORIKAL
# ==================================================

class NaiveBayes:

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):

        self.features = list(X.columns)
        self.classes = list(y.unique())
        self.total = len(y)
        self.class_counts = {}
        self.priors = {}
        self.categories = {}
        self.probabilities = {}

        for feature in self.features:
            self.categories[feature] = list(
                X[feature].astype(str).unique()
            )

        for kelas in self.classes:

            jumlah_kelas = int((y == kelas).sum())

            self.class_counts[kelas] = jumlah_kelas
            self.priors[kelas] = jumlah_kelas / self.total
            self.probabilities[kelas] = {}

            for feature in self.features:

                self.probabilities[kelas][feature] = {}

                data_kelas = X.loc[
                    y == kelas, feature
                ].astype(str)

                k = len(self.categories[feature])

                for kategori in self.categories[feature]:

                    jumlah = int(
                        (data_kelas == kategori).sum()
                    )

                    penyebut = (
                        jumlah_kelas + self.alpha * k
                    )

                    peluang = (
                        (jumlah + self.alpha) / penyebut
                        if penyebut > 0 else 0
                    )

                    self.probabilities[kelas][feature][kategori] = peluang

        return self

    def predict_one(self, data):

        scores = {}

        for kelas in self.classes:

            skor = self.priors[kelas]

            for feature in self.features:

                nilai = str(data[feature])

                peluang = self.probabilities[kelas][feature].get(
                    nilai,
                    self.alpha / (
                        self.class_counts[kelas]
                        + self.alpha * len(self.categories[feature])
                    ) if self.alpha > 0 else 0
                )

                skor *= peluang

            scores[kelas] = skor

        total = sum(scores.values())

        if total == 0:
            posterior = {kelas: 0 for kelas in self.classes}
            prediksi = None
        else:
            posterior = {
                kelas: skor / total
                for kelas, skor in scores.items()
            }
            prediksi = max(scores, key=scores.get)

        return prediksi, posterior, scores


# ==================================================
# JUDUL
# ==================================================

st.title("📊 Aplikasi Klasifikasi Naive Bayes")
st.write(
    "Aplikasi klasifikasi data menggunakan algoritma "
    "Naive Bayes dengan dataset CSV dan Excel."
)

st.divider()


# ==================================================
# UPLOAD DATASET
# ==================================================

st.sidebar.header("📁 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Pilih file CSV atau Excel",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    try:
        sheets = read_file(
            uploaded_file.getvalue(),
            uploaded_file.name
        )

        if len(sheets) > 1:
            sheet_name = st.sidebar.selectbox(
                "Pilih Sheet Excel",
                list(sheets.keys())
            )
        else:
            sheet_name = list(sheets.keys())[0]

        df = sheets[sheet_name].copy()

    except Exception as error:
        st.error(f"Gagal membaca file: {error}")
        st.stop()

else:

    default_file = BASE_DIR / "data.csv"

    if default_file.exists():
        try:
            df = pd.read_csv(default_file)
            st.sidebar.info("Menggunakan dataset bawaan.")
        except Exception as error:
            st.error(f"Gagal membaca data.csv: {error}")
            st.stop()
    else:
        st.info("Silakan upload dataset CSV atau Excel melalui sidebar.")
        st.stop()


# ==================================================
# MEMBERSIHKAN DATA
# ==================================================

df.columns = df.columns.astype(str).str.strip()
df = df.dropna(how="all")

if len(df.columns) < 2:
    st.error("Dataset harus memiliki minimal dua kolom.")
    st.stop()

if df.empty:
    st.error("Dataset kosong.")
    st.stop()

# Ubah nilai menjadi teks agar bisa diproses sebagai kategori.
df = df.fillna("Tidak diketahui")

for column in df.columns:
    df[column] = df[column].astype(str).str.strip()

st.sidebar.success(f"Dataset terbaca: {len(df)} baris")


# ==================================================
# PILIH TARGET DAN ATRIBUT
# ==================================================

st.header("⚙️ Pengaturan Klasifikasi")

col1, col2 = st.columns(2)

with col1:
    target = st.selectbox(
        "Pilih kolom target / label",
        options=list(df.columns),
        index=len(df.columns) - 1
    )

with col2:
    pilihan_fitur = [
        col for col in df.columns if col != target
    ]

    features = st.multiselect(
        "Pilih atribut prediksi",
        options=pilihan_fitur,
        default=pilihan_fitur
    )

alpha = st.selectbox(
    "Nilai Laplace Smoothing",
    [0.0, 0.1, 0.5, 1.0, 2.0],
    index=3
)

if not features:
    st.warning("Pilih minimal satu atribut prediksi.")
    st.stop()

if df[target].nunique() < 2:
    st.error("Kolom target harus memiliki minimal dua kelas.")
    st.stop()

X = df[features].copy()
y = df[target].copy()

model = NaiveBayes(alpha=alpha)
model.fit(X, y)


# ==================================================
# NAVIGASI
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

    st.header("Informasi Dataset")

    c1, c2, c3 = st.columns(3)

    c1.metric("Jumlah Data", len(df))
    c2.metric("Jumlah Atribut", len(features))
    c3.metric("Jumlah Kelas", len(model.classes))

    st.subheader("Data yang Digunakan")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Distribusi Target")

    distribusi = df[target].value_counts()

    st.bar_chart(distribusi)

    st.subheader("Informasi Atribut")

    informasi = []

    for feature in features:
        informasi.append({
            "Atribut": feature,
            "Jumlah Kategori": df[feature].nunique(),
            "Kategori": ", ".join(
                df[feature].unique()[:20]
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

    st.header("Perhitungan Probabilitas Naive Bayes")

    st.subheader("1. Probabilitas Prior")

    prior_data = []

    for kelas in model.classes:
        prior_data.append({
            "Kelas": kelas,
            "Jumlah Data": model.class_counts[kelas],
            "Probabilitas": model.priors[kelas]
        })

    st.dataframe(
        pd.DataFrame(prior_data),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("2. Probabilitas Kondisional")

    for feature in features:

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

    st.info(f"Nilai Laplace Smoothing: {alpha}")


# ==================================================
# TAB 3 - PREDIKSI
# ==================================================

with tab3:

    st.header("Prediksi Data Baru")

    st.write(
        "Pilih nilai atribut untuk memprediksi kelas target."
    )

    with st.form("form_prediksi"):

        input_data = {}

        columns = st.columns(2)

        for index, feature in enumerate(features):

            with columns[index % 2]:

                kategori = model.categories[feature]

                input_data[feature] = st.selectbox(
                    feature,
                    kategori,
                    key=f"prediksi_{index}"
                )

        submit = st.form_submit_button(
            "🔮 Prediksi Sekarang",
            use_container_width=True
        )

    if submit:

        prediksi, posterior, scores = model.predict_one(
            input_data
        )

        st.divider()

        if prediksi is None:
            st.warning("Prediksi tidak dapat ditentukan.")
        else:
            st.success(f"Hasil Prediksi: {prediksi}")

        st.subheader("Data Input")

        st.dataframe(
            pd.DataFrame([input_data]),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Hasil Probabilitas")

        hasil = []

        for kelas in model.classes:
            hasil.append({
                "Kelas": kelas,
                "Skor": scores[kelas],
                "Probabilitas": posterior[kelas],
                "Persentase": posterior[kelas] * 100
            })

        hasil_df = pd.DataFrame(hasil)

        st.dataframe(
            hasil_df,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            hasil_df.set_index("Kelas")["Probabilitas"]
        )


# ==================================================
# TAB 4 - SEMUA KOMBINASI
# ==================================================

with tab4:

    st.header("Prediksi Semua Kombinasi")

    total_kombinasi = 1

    for feature in features:
        total_kombinasi *= len(model.categories[feature])

    st.metric("Total Kombinasi", total_kombinasi)

    if total_kombinasi > 10000:

        st.warning(
            "Kombinasi terlalu banyak. Kurangi jumlah kategori "
            "atau atribut."
        )

    elif st.button(
        "Hitung Semua Kombinasi",
        use_container_width=True
    ):

        hasil_kombinasi = []

        semua_kategori = [
            model.categories[feature]
            for feature in features
        ]

        for kombinasi in product(*semua_kategori):

            data_uji = dict(
                zip(features, kombinasi)
            )

            prediksi, posterior, scores = model.predict_one(
                data_uji
            )

            row = data_uji.copy()
            row["Prediksi"] = (
                prediksi if prediksi is not None else "Tidak diketahui"
            )

            for kelas in model.classes:
                row[f"Probabilitas {kelas}"] = posterior[kelas]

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

        st.download_button(
            "Download Hasil Excel",
            data=hasil_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_naive_bayes.csv",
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
        Naive Bayes merupakan algoritma klasifikasi yang menggunakan
        prinsip probabilitas dan Teorema Bayes untuk memprediksi
        suatu kelas berdasarkan data yang tersedia.
        Algoritma ini mengasumsikan setiap atribut saling independen.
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

    st.subheader("4. Probabilitas Kondisional")

    st.latex(
        r"P(x_i|C) = \frac{N_{x_i,C}}{N_C}"
    )

    st.subheader("5. Laplace Smoothing")

    st.latex(
        r"P(x_i|C) = \frac{N_{x_i,C}+\alpha}{N_C+\alpha k}"
    )

    st.write(
        "Laplace Smoothing membantu menghindari probabilitas nol "
        "ketika suatu kategori tidak ditemukan pada kelas tertentu."
    )

    st.subheader("6. Tahapan Algoritma")

    st.markdown("""
    1. Mengunggah dataset.
    2. Memilih kolom target.
    3. Memilih atribut prediksi.
    4. Menghitung probabilitas prior.
    5. Menghitung probabilitas kondisional.
    6. Memasukkan data baru.
    7. Menghitung probabilitas setiap kelas.
    8. Menentukan kelas dengan probabilitas tertinggi.
    """)

    st.subheader("7. Kesimpulan")

    st.write(
        """
        Naive Bayes dapat digunakan untuk mengklasifikasikan data
        berdasarkan perhitungan probabilitas. Aplikasi ini mendukung
        pemilihan atribut dan target secara fleksibel sehingga dapat
        digunakan untuk berbagai dataset kategorikal.
        """
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Aplikasi Klasifikasi Naive Bayes | Python & Streamlit"
)
