import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def asset_path(filename):
    return BASE_DIR / filename

# ─── PAGE CONFIG ───────────────────────────────────────────
st.set_page_config(
    page_title="Analisis Sentimen Twitter",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── LOAD ASSETS ───────────────────────────────────────────
@st.cache_resource
def load_model():
    model = joblib.load(asset_path("best_model.pkl"))
    vectorizer = joblib.load(asset_path("tfidf_vectorizer.pkl"))
    return model, vectorizer

@st.cache_data
def load_lexicon():
    df_pos = pd.read_csv(
        asset_path("positive.tsv"),
        sep="\t",
        dtype={"word": str},
    )
    df_neg = pd.read_csv(
        asset_path("negative.tsv"),
        sep="\t",
        dtype={"word": str},
    )

    df_pos["weight"] = pd.to_numeric(df_pos["weight"], errors="coerce")
    df_neg["weight"] = pd.to_numeric(df_neg["weight"], errors="coerce")
    df_pos = df_pos.dropna(subset=["word", "weight"])
    df_neg = df_neg.dropna(subset=["word", "weight"])

    pos_dict = dict(zip(df_pos["word"], df_pos["weight"]))
    neg_dict = dict(zip(df_neg["word"], df_neg["weight"]))
    return pos_dict, neg_dict

@st.cache_data
def load_model_info():
    with asset_path("model_info.json").open("r", encoding="utf-8") as f:
        return json.load(f)

model, vectorizer = load_model()
lexicon_pos, lexicon_neg = load_lexicon()
model_info = load_model_info()

# ─── PREPROCESSING ─────────────────────────────────────────
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if len(t) > 2]
    return ' '.join(tokens)

def predict_sentiment(text):
    clean = preprocess_text(text)
    if not clean:
        return "netral", 0.0, {}
    
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]
    
    # Probabilitas (jika model support predict_proba)
    try:
        proba = model.predict_proba(vec)[0]
        conf = float(max(proba))
        label_map = {0: 'negatif', 1: 'netral', 2: 'positif'}
        proba_dict = {
            label_map.get(int(kelas), str(kelas)): float(prob)
            for kelas, prob in zip(model.classes_, proba)
        }
    except (AttributeError, NotImplementedError):
        conf = 1.0
        proba_dict = {}
    
    label_map = {0: 'negatif', 1: 'netral', 2: 'positif'}
    return label_map.get(int(pred), str(pred)), conf, proba_dict

def get_sentiment_words(text):
    tokens = preprocess_text(text).split()
    pos_words = [(t, lexicon_pos[t]) for t in tokens if t in lexicon_pos]
    neg_words = [(t, lexicon_neg[t]) for t in tokens if t in lexicon_neg]
    return pos_words, neg_words

# ─── SIDEBAR ───────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/6/6f/Logo_of_Twitter.svg", width=60)
    st.title("Menu Navigasi")
    
    halaman = st.radio("Pilih Halaman:", [
        "Prediksi Sentimen",
        "Informasi Dataset & Model",
        "Evaluasi Model"
    ])
    
    st.markdown("---")
    st.markdown("**Tentang Aplikasi**")
    st.markdown("""
    Aplikasi ini menganalisis sentimen tweet 
    berbahasa Indonesia menggunakan Lexicon InSet untuk auto-labeling dan Machine Learning untuk klasifikasi
    """)

# ─── HALAMAN 1: PREDIKSI ───────────────────────────────────
if halaman == "Prediksi Sentimen":
    st.title("Prediksi Sentimen Tweet")
    st.markdown("Masukkan teks tweet untuk dianalisis sentimennya.")
    
    # Input teks
    input_text = st.text_area(
        "Masukkan teks tweet:",
        placeholder="Contoh: Pemerintah harusnya lebih memperhatikan rakyat kecil...",
        height=120
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        btn_predict = st.button("Analisis", type="primary", use_container_width=True)
    with col2:
        btn_clear = st.button("Hapus", use_container_width=True)
    
    if btn_clear:
        st.rerun()
    
    if btn_predict and input_text.strip():
        with st.spinner("Menganalisis sentimen..."):
            label, confidence, proba = predict_sentiment(input_text)
            pos_words, neg_words = get_sentiment_words(input_text)
        
        st.markdown("---")
        
        # Tampilkan hasil
        emoji_map = {'positif': '😊', 'negatif': '😠', 'netral': '😐'}
        color_map = {'positif': '#2ecc71', 'negatif': '#e74c3c', 'netral': '#95a5a6'}
        
        col_res, col_detail = st.columns([1, 2])
        
        with col_res:
            st.markdown(f"""
            <div style="
                background-color: {color_map[label]}22;
                border: 3px solid {color_map[label]};
                border-radius: 15px;
                padding: 20px;
                text-align: center;
            ">
                <h1 style="color:{color_map[label]}; margin:0;">{emoji_map[label]}</h1>
                <h2 style="color:{color_map[label]}; margin:5px 0; text-transform:uppercase;">
                    {label}
                </h2>
                {"<p style='color:gray;'>Confidence: {:.1f}%</p>".format(confidence*100) if proba else ""}
            </div>
            """, unsafe_allow_html=True)
        
        with col_detail:
            if proba:
                st.markdown("**Probabilitas per Kelas:**")
                for kelas, prob in sorted(proba.items(), key=lambda x: x[1], reverse=True):
                    bar_color = color_map[kelas]
                    st.markdown(f"**{emoji_map[kelas]} {kelas.capitalize()}**")
                    st.progress(prob, text=f"{prob*100:.1f}%")
            
            # Kata-kata sentimen yang ditemukan
            if pos_words or neg_words:
                st.markdown("**Kata Kunci Sentimen:**")
                if pos_words:
                    pos_str = " | ".join([f"*{w}* ({s:+.1f})" for w, s in pos_words[:5]])
                    st.success(f"Positif: {pos_str}")
                if neg_words:
                    neg_str = " | ".join([f"*{w}* ({s:.1f})" for w, s in neg_words[:5]])
                    st.error(f"Negatif: {neg_str}")
        
        # Teks setelah preprocessing
        with st.expander("Lihat Teks Setelah Preprocessing"):
            st.code(preprocess_text(input_text))
    
    elif btn_predict and not input_text.strip():
        st.warning("Harap masukkan teks terlebih dahulu!")

# ─── HALAMAN 2: INFO DATASET & MODEL ───────────────────────
elif halaman == "Informasi Dataset & Model":
    st.title("Informasi Dataset & Model")
    
    # Info Dataset
    st.header("Dataset")
    col1, col2, col3 = st.columns(3)
    
    dist = model_info.get('class_distribution', {})
    total = model_info.get('dataset_size', 0)
    
    with col1:
        st.metric("Total Tweet", f"{total:,}")
    with col2:
        st.metric("Training Set", f"{model_info.get('train_size', 0):,}")
    with col3:
        st.metric("Test Set", f"{model_info.get('test_size', 0):,}")
    
    st.markdown("**Distribusi Kelas:**")
    if dist:
        df_dist = pd.DataFrame(list(dist.items()), columns=['Sentimen', 'Jumlah'])
        df_dist['Persentase'] = (df_dist['Jumlah'] / df_dist['Jumlah'].sum() * 100).round(2)
        df_dist['Persentase'] = df_dist['Persentase'].astype(str) + '%'
        st.dataframe(df_dist, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Info Labeling
    st.header("Metode Labeling: InSet Lexicon")
    st.markdown("""
    Dataset ini **tidak memiliki label sentimen bawaan**, sehingga pelabelan dilakukan 
    secara otomatis menggunakan **InSet (Indonesian Sentiment Lexicon)** oleh Fajri Koto et al.
    
    | Aspek | Keterangan |
    |-------|-----------|
    | Sumber | [github.com/fajri91/InSet](https://github.com/fajri91/InSet) |
    | Kosa kata positif | ~3.000+ kata |
    | Kosa kata negatif | ~7.000+ kata |
    | Format | Kata + Bobot numerik |
    
    **Aturan pelabelan:**
    - Skor positif > negatif → **Positif**
    - Skor negatif > positif → **Negatif**  
    - Skor seimbang / tidak ada kata ditemukan → **Netral** 
    """)
    
    st.markdown("---")
    
    # Info Model
    st.header("Model yang Digunakan")
    st.markdown(f"""
    **Model terbaik:** `{model_info.get('best_model', '-')}`
    
    Empat model dievaluasi dan dibandingkan:
    
    | Model | Kelebihan | Kekurangan |
    |-------|-----------|-----------|
    | **Random Forest** | Robust, tidak mudah overfit | Lebih lambat |
    | **Naive Bayes** | Sangat cepat, baseline klasik | Asumsi independensi |
    | **SVM (LinearSVC)** | Akurat untuk teks | Tidak ada probabilitas langsung |
    | **Gradient Boosting** | Performa tinggi | Lebih lambat dari RF |
    
    **Fitur teks:** TF-IDF (unigram + bigram, max 5.000 fitur)
    """)

# ─── HALAMAN 3: EVALUASI MODEL ─────────────────────────────
elif halaman == "Evaluasi Model":
    st.title("Evaluasi Model")
    
    all_models = model_info.get('all_models', [])
    
    if all_models:
        df_eval = pd.DataFrame(all_models)
        df_eval = df_eval.sort_values('Accuracy', ascending=False).reset_index(drop=True)
        df_eval.index += 1
        
        # Metric utama
        best = df_eval.iloc[0]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Model Terbaik", best['Model'])
        with col2:
            st.metric("Accuracy", f"{best['Accuracy']:.2f}%")
        with col3:
            st.metric("F1-Score", f"{best['F1-Weighted']:.4f}")
        
        st.markdown("---")
        st.subheader("Perbandingan Semua Model")
        
        # Styling tabel
        def highlight_best(s):
            is_max = s == s.max()
            return ['background-color: #d4edda; font-weight: bold' if v else '' for v in is_max]
        
        styled = df_eval.style.apply(highlight_best, subset=['Accuracy', 'F1-Weighted'])
        st.dataframe(styled, use_container_width=True)
        
        # Bar chart
        st.subheader("Visualisasi Perbandingan")
        tab1, tab2 = st.tabs(["Accuracy", "F1-Score"])
        
        with tab1:
            st.bar_chart(
                df_eval.set_index('Model')['Accuracy'],
                color='#3498db',
                height=300
            )
        with tab2:
            st.bar_chart(
                df_eval.set_index('Model')['F1-Weighted'],
                color='#2ecc71',
                height=300
            )
        
        st.markdown("---")
        st.info("""
        **Catatan Metrik:**
        - **Accuracy**: Persentase prediksi yang benar dari total data
        - **F1-Score (Weighted)**: Rata-rata F1 tiap kelas, 
          diperhitungkan berdasarkan jumlah sampel per kelas — 
          cocok untuk dataset yang tidak seimbang
        """)
    else:
        st.warning("Data evaluasi tidak tersedia. Pastikan model_info.json lengkap.")

# ─── FOOTER ────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:gray;'>"
    "Dibuat dengan menggunakan Streamlit | "
    "Lexicon: InSet (Fajri Koto et al.) | "
    "Dataset: Twitter Indonesia"
    "</p>",
    unsafe_allow_html=True
)
