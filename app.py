import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import joblib
import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Analisis Sentimen Flip",
    page_icon="📊",
    layout="wide"
)

# --- 2. FUNGSI LOADER (CACHE) ---
@st.cache_resource
def load_resources():
    # Load Model dan Vectorizer
    # Pastikan file .joblib ini ada di folder yang sama
    try:
        tfidf = joblib.load('vectorizer_tfidf.joblib')
        model_nb = joblib.load('model_sentiment_nb.joblib')
    except FileNotFoundError:
        st.error("File model (.joblib) tidak ditemukan. Pastikan file ada di folder proyek.")
        return None, None
    return tfidf, model_nb

@st.cache_data
def load_data():
    # Load Data CSV/Excel
    try:
        # Coba dari file Excel yang di-export dari notebook
        df = pd.read_excel('Dataset_Final_Project_Flip.xlsx', sheet_name='Data Preprocessed (Clean)')
    except FileNotFoundError:
        try:
            # Coba cari file dengan timestamp
            import glob
            files = glob.glob('Dataset_Final_Project_Flip_*.xlsx')
            if files:
                df = pd.read_excel(files[0], sheet_name='Data Preprocessed (Clean)')
            else:
                return None
        except:
            return None
    except:
        return None

    # Labeling (Rating -> Sentimen) jika belum ada
    def pelabelan(rating):
        if rating >= 4:
            return 'Positif'
        elif rating <= 2:
            return 'Negatif'
        else:
            return 'Netral'
            
    if 'sentiment' not in df.columns and 'Sentimen' in df.columns:
        df['sentiment'] = df['Sentimen']
    elif 'sentiment' not in df.columns and 'Rating' in df.columns:
        df['sentiment'] = df['Rating'].apply(pelabelan)
        
    if 'Tanggal Ulasan' in df.columns:
        df['Tanggal Ulasan'] = pd.to_datetime(df['Tanggal Ulasan'], errors='coerce')
    elif 'Tanggal_Ulasan' in df.columns:
        df['Tanggal Ulasan'] = pd.to_datetime(df['Tanggal_Ulasan'], errors='coerce')
    return df

# Panggil Fungsi Load
tfidf, model_nb = load_resources()
df = load_data()

# Cek Data
if df is None:
    st.error("❌ File data tidak ditemukan. Pastikan file Excel hasil export dari notebook ada di folder ini.")
    st.info("💡 File yang dicari: Dataset_Final_Project_Flip.xlsx atau Dataset_Final_Project_Flip_*.xlsx")
    st.stop()

if tfidf is None or model_nb is None:
    st.error("❌ File model tidak ditemukan. Pastikan file model_sentiment_nb.joblib dan vectorizer_tfidf.joblib ada.")
    st.stop()

# --- 3. FUNGSI CLEANING (PENTING UNTUK PREDIKSI) ---
factory = StemmerFactory()
stemmer = factory.create_stemmer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'@[^\s]+', '', text) # Hapus user
    text = re.sub(r'\w*\d\w*', '', text) # Hapus angka
    text = re.sub(r'http\S+', '', text) # Hapus URL
    # text = stemmer.stem(text) # Opsional: Aktifkan jika saat training pakai stemming
    return text

# --- 4. SIDEBAR NAVIGASI ---
st.sidebar.title("📱 Navigasi")
menu = st.sidebar.radio(
    "Pilih Menu:",
    # Tambahkan menu baru di sini
    ["Dashboard Ringkasan", "Analisis Tren Waktu", "Analisis Sentimen (Prediksi)", "WordCloud", "Tabel Data Asli"]
)

# ==============================================================================
# HALAMAN 1: DASHBOARD RINGKASAN
# ==============================================================================
if menu == "Dashboard Ringkasan":
    st.title("📊 Dashboard Analisis Ulasan Flip")
    
    sentiment_counts = df['sentiment'].value_counts()
    
    col1, col2 = st.columns(2)

    # Grafik Batang
    with col1:
        st.subheader("Distribusi Sentimen")
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = {'Positif': '#66c2a5', 'Netral': '#fc8d62', 'Negatif': '#8da0cb'}
        sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette=colors, ax=ax)
        ax.set_ylabel("Jumlah")
        st.pyplot(fig)

    # Grafik Pie
    with col2:
        st.subheader("Proporsi Sentimen")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(
            sentiment_counts, 
            labels=sentiment_counts.index, 
            autopct='%1.1f%%', 
            colors=[colors.get(x, '#ddd') for x in sentiment_counts.index]
        )
        st.pyplot(fig)

    # Statistik Angka
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ulasan", len(df))
    c2.metric("Positif", sentiment_counts.get('Positif', 0))
    c3.metric("Netral", sentiment_counts.get('Netral', 0))
    c4.metric("Negatif", sentiment_counts.get('Negatif', 0))

# ==============================================================================
# HALAMAN 2: PREDIKSI (ANALISIS SENTIMEN)
# ==============================================================================
elif menu == "Analisis Sentimen (Prediksi)":
    st.title("🤖 Prediksi Sentimen Otomatis")
    st.write("Masukkan ulasan baru untuk memprediksi apakah sentimennya Positif atau Negatif.")

    input_text = st.text_area("Ketik ulasan di sini:", height=150)

    if st.button("Analisis Sekarang"):
        if input_text and tfidf and model_nb:
            # 1. Bersihkan teks input
            cleaned_input = clean_text(input_text)
            
            # 2. Transform ke angka (Vectorize)
            text_vector = tfidf.transform([cleaned_input])
            
            # 3. Prediksi
            prediction = model_nb.predict(text_vector)[0]
            
            # Kita siapkan kamus penerjemah
            # Pastikan tipe datanya cocok (kadang keluar sebagai angka, kadang string)
            kamus_sentimen = {
                0: "Negatif", 
                1: "Netral", 
                2: "Positif",
                '0': "Negatif", 
                '1': "Netral", 
                '2': "Positif"
            }
            
            # Cek apakah hasil prediksi ada di kamus (0, 1, atau 2)
            if prediction in kamus_sentimen:
                hasil_label = kamus_sentimen[prediction]
                
                # Tampilkan sesuai warna
                st.markdown("---")
                if hasil_label == "Positif":
                    st.success(f"Hasil Prediksi: **{hasil_label}** 😄")
                elif hasil_label == "Negatif":
                    st.error(f"Hasil Prediksi: **{hasil_label}** 😡")
                else:
                    st.warning(f"Hasil Prediksi: **{hasil_label}** 😐")
            
            # Jaga-jaga jika model memprediksi langsung berupa Teks (misal "Positif")
            else:
                st.markdown("---")
                if prediction == 'Positif':
                    st.success(f"Hasil Prediksi: **{prediction}** 😄")
                elif prediction == 'Negatif':
                    st.error(f"Hasil Prediksi: **{prediction}** 😡")
                else:
                    st.warning(f"Hasil Prediksi: **{prediction}** 😐")
        elif not input_text:
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
        else:
            st.error("Model belum dimuat dengan benar.")

# ==============================================================================
# HALAMAN 3: WORDCLOUD
# ==============================================================================
elif menu == "WordCloud":
    st.title("☁️ WordCloud Ulasan")
    
    pilihan = st.selectbox("Pilih Sentimen:", ["Positif", "Negatif", 'Netral'])
    
    df_filtered = df[df['sentiment'] == pilihan]
    
    if not df_filtered.empty:
        text = " ".join(review for review in df_filtered['Ulasan'].astype(str))
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis("off")
        st.pyplot(fig)
    else:
        st.info("Tidak ada data untuk sentimen ini.")

# ==============================================================================
# HALAMAN 4: TABEL DATA ASLI (PERBAIKAN ERROR)
# ==============================================================================
elif menu == "Tabel Data Asli":
    st.title("📋 Data Ulasan Lengkap")
    
    # PERBAIKAN DI SINI:
    # Menggunakan 'Nama Pengguna' (sesuai Excel) bukan 'Pengguna'
    # Menggunakan try-except untuk mencegah error jika kolom tidak ada
    try:
        cols_to_show = ['Nama Pengguna', 'Rating', 'Ulasan', 'sentiment', 'Tanggal']
        # Filter hanya kolom yang benar-benar ada di data
        valid_cols = [c for c in cols_to_show if c in df.columns]
        
        st.dataframe(df[valid_cols])
    except KeyError as e:
        st.error(f"Terjadi kesalahan kolom: {e}")
        st.write("Daftar kolom yang tersedia di file Anda:", df.columns.tolist())
        
# ==============================================================================
# HALAMAN BARU: ANALISIS TREN WAKTU
# ==============================================================================
elif menu == "Analisis Tren Waktu":
    st.title("📈 Tren Sentimen dari Waktu ke Waktu")
    st.write("Melihat pergerakan jumlah ulasan Positif vs Negatif berdasarkan tanggal.")

    if 'Tanggal Ulasan' in df.columns:
        # Pilihan Filter Waktu (Harian atau Bulanan)
        opsi_waktu = st.selectbox("Pilih Rentang Waktu:", ["Harian", "Bulanan"])
        
        # Logika Pengelompokan Data
        df['Date_Only'] = df['Tanggal Ulasan'].dt.date # Ambil tanggalnya saja (jam dibuang)
        
        if opsi_waktu == "Harian":
            # Kelompokkan per Tanggal dan Sentimen
            trend_data = df.groupby(['Date_Only', 'sentiment']).size().unstack(fill_value=0)
            format_tanggal = "%d-%m-%Y"
        else:
            # Kelompokkan per Bulan (Format YYYY-MM)
            # Kita buat kolom baru format bulan
            df['Month_Year'] = df['Tanggal Ulasan'].dt.to_period('M').astype(str)
            trend_data = df.groupby(['Month_Year', 'sentiment']).size().unstack(fill_value=0)
        
        # Pastikan kolom sentimen lengkap (agar tidak error jika salah satu kosong)
        for s in ['Positif', 'Negatif', 'Netral']:
            if s not in trend_data.columns:
                trend_data[s] = 0
                
        # --- MEMBUAT GRAFIK GARIS (LINE CHART) ---
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot Garis dengan warna konsisten
        if 'Positif' in trend_data.columns:
            ax.plot(trend_data.index.astype(str), trend_data['Positif'], marker='o', label='Positif', color='#66c2a5', linewidth=2)
        if 'Negatif' in trend_data.columns:
            ax.plot(trend_data.index.astype(str), trend_data['Negatif'], marker='o', label='Negatif', color='#8da0cb', linewidth=2)
        if 'Netral' in trend_data.columns:
            ax.plot(trend_data.index.astype(str), trend_data['Netral'], marker='o', label='Netral', color='#fc8d62', linestyle='--', linewidth=1)

        ax.set_title(f"Pergerakan Sentimen ({opsi_waktu})")
        ax.set_xlabel("Waktu")
        ax.set_ylabel("Jumlah Ulasan")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Rotasi label tanggal agar terbaca
        plt.xticks(rotation=45)
        
        st.pyplot(fig)
        
        # Tampilkan Tabel Data di Bawahnya (Expander)
        with st.expander("Lihat Data Angka Detail"):
            st.dataframe(trend_data)
            
    else:
        st.error("Kolom 'Tanggal' tidak ditemukan di data Anda. Pastikan nama kolomnya benar.")