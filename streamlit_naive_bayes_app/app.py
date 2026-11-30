
import itertools
from pathlib import Path
import pandas as pd
import streamlit as st
from naive_bayes import CategoricalNB

st.set_page_config(
    page_title="Naïve Bayes – Prediksi Investasi",
    page_icon="📊",
    layout="wide"
)

TARGET = "Investasi"

ORDER = {
    "Umur": ["Muda", "Paruh Baya", "Tua"],
    "Status": ["Lajang", "Menikah"],
    "Penghasilan": ["Tinggi", "Sedang", "Rendah"],
    "Hutang Konsumtif": ["Ya", "Tidak"],
}

# -------------------- DATA --------------------

@st.cache_data
def load_default() -> pd.DataFrame:
    BASE_DIR = Path(__file__).resolve().parent
    return pd.read_csv(BASE_DIR / "data.csv")


with st.sidebar:
    st.title("📊 Naïve Bayes")
    st.caption("Klasifikasi Investasi (Ya / Tidak)")
    st.markdown("**Tugas Kelompok – Supervised Learning**")
    st.markdown("Anggota:\n- Nama 1 (NIM)\n- Nama 2 (NIM)")
    st.divider()

    alpha = st.radio(
        "Laplace smoothing (α)",
        [0, 1],
        format_func=lambda a: (
            "α = 0 (tanpa smoothing – sesuai materi kuliah)"
            if a == 0 else "α = 1 (Laplace)"
        ),
        help="α = 0 adalah perhitungan murni. α = 1 menghindari probabilitas 0."
    )

    up = st.file_uploader(
        "Opsional: unggah CSV sendiri (kolom terakhir = kelas)",
        type="csv"
    )


# -------------------- LOAD DATA --------------------

try:
    df = load_default()
except FileNotFoundError:
    st.error(
        "File data.csv tidak ditemukan! "
        "Pastikan data.csv berada satu folder dengan app.py."
    )
    st.stop()

target = TARGET
order = ORDER

if up is not None:
    try:
        df = pd.read_csv(up)
        target = df.columns[-1]
        order = {}
        st.sidebar.success(
            f"Data terbaca: {len(df)} baris, kelas = '{target}'"
        )
    except Exception as e:
        st.sidebar.error(f"Gagal membaca CSV: {e}")

df = df.dropna().astype(str)

model = CategoricalNB(alpha=alpha).fit(df, target)

feats = model.features
classes = model.classes

st.title("Klasifikasi Naïve Bayes: Prediksi Keputusan Investasi")

st.write(
    "Aplikasi ini menghitung klasifikasi **Naïve Bayes** "
    "(atribut kategorikal) langkah demi langkah: "
    "dari data latih → tabel peluang → perhitungan peluang kelas → keputusan."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📁 Dataset",
    "🧮 Tabel Probabilitas",
    "🔮 Prediksi Data Uji",
    "🗂️ Semua Kombinasi (???)",
    "ℹ️ Teori"
])

# -------------------- TAB 1 --------------------

with tab1:
    st.subheader("Data Latih")

    c1, c2, c3 = st.columns(3)

    c1.metric("Jumlah data latih", len(df))

    for col, c in zip(classes, (c2, c3)):
        c.metric(
            f"Investasi = {col}",
            int(model.class_count[col])
        )

    st.dataframe(df, hide_index=True)

    st.download_button(
        "⬇️ Unduh data (CSV)",
        df.to_csv(index=False).encode(),
        "data_latih.csv",
        "text/csv"
    )

# -------------------- TAB 2 --------------------

with tab2:
    st.subheader("Probabilitas Prior P(Kelas)")

    pt = model.prior_table()
    pt["Nilai"] = pt["Nilai"].round(4)

    st.dataframe(pt, hide_index=True)

    st.subheader("Probabilitas Bersyarat P(Atribut | Kelas)")

    cols = st.columns(2)

    for i, f in enumerate(feats):
        with cols[i % 2]:
            st.markdown(f"**{f}**")
            st.dataframe(
                model.likelihood_table(f),
                hide_index=True
            )

# -------------------- TAB 3 --------------------

with tab3:
    st.subheader("Masukkan Data Uji")

    st.caption(
        "Default = data uji pada soal: Paruh Baya, Menikah, "
        "Penghasilan Rendah, Hutang Konsumtif Tidak."
    )

    defaults = {
        "Umur": "Paruh Baya",
        "Status": "Menikah",
        "Penghasilan": "Rendah",
        "Hutang Konsumtif": "Tidak"
    }

    x = {}
    cols = st.columns(len(feats))

    for col, f in zip(cols, feats):
        opts = order.get(f, model.values[f])

        idx = (
            opts.index(defaults[f])
            if f in defaults and defaults[f] in opts
            else 0
        )

        x[f] = col.selectbox(f, opts, index=idx)

    scores = model.scores(x)
    proba = model.predict_proba(x)
    best = max(scores, key=scores.get)

    st.divider()
    st.subheader("Langkah Perhitungan")

    for c in classes:
        with st.expander(f"Kelas **{c}**", expanded=True):

            st.markdown(
                f"- P({c}) = {model.class_count[c]}/{model.n} "
                f"= {model.prior(c):.4f}"
            )

            for f in feats:
                cnt = model.count[f][x[f]][c]
                k = len(model.values[f])

                if alpha == 0:
                    frac = f"{cnt}/{model.class_count[c]}"
                else:
                    frac = (
                        f"({cnt}+{alpha})/"
                        f"({model.class_count[c]}+{alpha}×{k})"
                    )

                st.markdown(
                    f"- P({f}={x[f]} | {c}) = {frac} "
                    f"= {model.likelihood(f, x[f], c):.4f}"
                )

            prod = " × ".join(
                f"{v:.4f}"
                for v in (
                    [model.prior(c)] +
                    [
                        model.likelihood(f, x[f], c)
                        for f in feats
                    ]
                )
            )

            st.markdown(
                f"**Skor {c}** = {prod} = **{scores[c]:.6f}**"
            )

    st.subheader("Normalisasi & Keputusan")

    total = sum(scores.values())
    cols = st.columns(len(classes))

    for col, c in zip(cols, classes):
        col.metric(
            f"P({c} | X)",
            f"{proba[c]*100:.2f}%",
            help=f"{scores[c]:.6f} / {total:.6f}"
        )

    st.bar_chart(
        pd.DataFrame({"Probabilitas": proba}),
        horizontal=True
    )

    if best == "Ya":
        st.success(
            f"✅ Hasil klasifikasi: **{target} = {best}** "
            f"(probabilitas {proba[best]*100:.2f}%)"
        )
    else:
        st.warning(
            f"⚠️ Hasil klasifikasi: **{target} = {best}** "
            f"(probabilitas {proba[best]*100:.2f}%)"
        )

# -------------------- TAB 4 --------------------

with tab4:
    st.subheader("Prediksi Seluruh Kombinasi Atribut")

    st.caption(
        "Tabel lengkap seluruh kombinasi atribut. "
        "Baris yang ada di data latih memakai label aslinya; "
        "baris yang sebelumnya bertanda ??? diisi oleh prediksi model."
    )

    combos = pd.DataFrame(
        list(
            itertools.product(
                *[order.get(f, model.values[f]) for f in feats]
            )
        ),
        columns=feats
    )

    known = {
        tuple(r[f] for f in feats): r[target]
        for _, r in df.iterrows()
    }

    rows = []

    for _, r in combos.iterrows():
        key = tuple(r[f] for f in feats)
        xx = {f: r[f] for f in feats}

        p = model.predict_proba(xx)
        pred = max(p, key=p.get)

        rows.append({
            **xx,
            target: known.get(key, pred),
            "Sumber": "Data latih" if key in known else "Prediksi",
            "P(Ya)": round(p.get("Ya", 0) * 100, 2),
            "Prediksi model": pred
        })

    out = pd.DataFrame(rows)

    only_pred = st.checkbox(
        "Tampilkan hanya baris yang diprediksi (bekas ???)",
        value=False
    )

    show = (
        out[out["Sumber"] == "Prediksi"]
        if only_pred else out
    )

    def hl(row):
        c = (
            "background-color: #fff3cd"
            if row["Sumber"] == "Prediksi" else ""
        )
        return [c] * len(row)

    st.dataframe(
        show.style.apply(hl, axis=1),
        hide_index=True,
        height=600
    )

    n_pred = int((out["Sumber"] == "Prediksi").sum())

    st.info(
        f"Total kombinasi: {len(out)} | "
        f"dari data latih: {len(out)-n_pred} | "
        f"diprediksi: {n_pred}"
    )

    st.download_button(
        "⬇️ Unduh hasil (CSV)",
        out.to_csv(index=False).encode(),
        "hasil_prediksi_semua_kombinasi.csv",
        "text/csv"
    )

    acc = sum(
        model.predict(r.drop(target).to_dict()) == r[target]
        for _, r in df.iterrows()
    ) / len(df)

    st.metric(
        "Akurasi pada data latih (resubstitution)",
        f"{acc*100:.2f}%"
    )

# -------------------- TAB 5 --------------------

with tab5:
    st.subheader("Teorema Bayes")

    st.latex(r"P(C|X) = \frac{P(X|C)\,P(C)}{P(X)}")

    st.write("Dengan asumsi atribut saling bebas (naïve):")

    st.latex(
        r"P(C|X) \propto P(C)\prod_{i=1}^{n} P(x_i|C)"
    )

    st.write("Kelas dengan nilai terbesar dipilih (aturan MAP):")

    st.latex(
        r"\hat{C} = \arg\max_C P(C)\prod_i P(x_i|C)"
    )

    st.write("Normalisasi agar jumlah peluang = 1:")

    st.latex(
        r"P(C_j|X) = \frac{S_j}{\sum_k S_k}"
    )

    st.write("Laplace smoothing (jika α > 0):")

    st.latex(
        r"P(x_i|C) = \frac{n_{x_i,C}+\alpha}{n_C+\alpha k}"
    )
s
