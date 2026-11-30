# Klasifikasi Naïve Bayes – Prediksi Investasi (Streamlit)

Aplikasi web untuk tugas kelompok *Supervised Learning – Naïve Bayes*.

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Berkas
- `app.py` – antarmuka Streamlit
- `naive_bayes.py` – implementasi Naïve Bayes kategorikal dari nol
- `data.csv` – 19 data latih
- `requirements.txt` – dependensi

## Deploy ke Streamlit Community Cloud
1. Upload seluruh folder ke repository GitHub (public).
2. Buka https://share.streamlit.io → *Create app* → pilih repo, branch `main`, main file `app.py`.
3. Klik *Deploy*.
