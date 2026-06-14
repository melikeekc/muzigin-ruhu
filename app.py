import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px


st.set_page_config(page_title="Müzik Analiz Projesi", page_icon="🎵", layout="wide")

st.markdown("""
    <style>
    
        .stApp {
        background-color: #121212 !important;
        color: #FFFFFF !important;
    }
    

        [data-testid="stSidebar"] {
        background-color: #000000 !important;
    }
    
    .main-title { 
        font-size:38px !important; 
        font-weight: 800; 
        color: #1DB954 !important; /* Spotify Yeşili */
        margin-bottom: 5px;
    }
    
    div[data-testid="stMetric"] {
        background-color: #181818 !important; 
        border: 1px solid #282828 !important;
        padding: 20px !important; 
        border-radius: 8px !important;
    }
    
    .stAlert {
        background-color: #181818 !important;
        color: #FFFFFF !important;
        border: 1px solid #282828 !important;
        border-radius: 8px !important;
    }
    
    div.stButton > button:first-child {
        background-color: #1DB954 !important;
        color: #000000 !important;
        font-weight: bold !important;
        border-radius: 50px !important; /* Oval Spotify butonu */
        border: none !important;
        padding: 10px 20px !important;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #1ed760 !important; /* Üzerine gelince biraz daha parlak yeşil */
        transform: scale(1.02);
    }
    
    /* Kod bloklarının renk uyumu */
    code {
        background-color: #282828 !important;
        color: #1DB954 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.write('<p class="main-title">🎵 Müzik Türü ve Karakter Analiz Merkezi</p>', unsafe_allow_html=True)
st.write("Yapay Zeka destekli müzik analizi projemize hoş geldiniz. Aşağıdan bir şarkı seçerek derinlemesine analizi başlatın.")

# 2. KAYDEDİLEN YAPAY ZEKA DOSYALARINI VE CSV'Yİ YÜKLEME
@st.cache_resource
def dosyaları_yukle():
    model = joblib.load('music_genre_model.pkl')
    scaler = joblib.load('scaler.pkl')
    le = joblib.load('label_encoder.pkl')
    df = pd.read_csv('features_30_sec.csv')
    return model, scaler, le, df

try:
    model, scaler, le, df = dosyaları_yukle()
except FileNotFoundError:
    st.error("🚨 Hata: Model dosyaları bulunamadı! Önce 'model_egitimi.py' dosyasını çalıştırmalısınız.")
    st.stop()

st.sidebar.header("🎛️ Kontrol Paneli")
st.sidebar.write("Analiz etmek istediğiniz örnek bir ses dosyası seçin:")

sarki_listesi = df['filename'].tolist()
secilen_sarki = st.sidebar.selectbox("Bir Şarkı Seçin:", sarki_listesi)

sarki_verisi = df[df['filename'] == secilen_sarki].iloc[0]

if st.sidebar.button("Yapay Zeka Analizini Başlat ✨", use_container_width=True):
    
    girdiler = sarki_verisi.drop(['filename', 'length', 'label']).values.reshape(1, -1)
    girdiler_scaled = scaler.transform(girdiler)
    

    tahmin_olasiliklari = model.predict_proba(girdiler_scaled)[0]
    
    tahmin_df = pd.DataFrame({
        'Tür': [tür.capitalize() for tür in le.classes_],
        'Güven Oranı (%)': np.round(tahmin_olasiliklari * 100, 2)
    }).sort_values(by='Güven Oranı (%)', ascending=False)
    
    en_yuksek_tur = tahmin_df.iloc[0]['Tür']
    en_yuksek_guven = tahmin_df.iloc[0]['Güven Oranı (%)']
    
    sol_sutun, sag_sutun = st.columns(2)
    
    with sol_sutun:
        st.subheader("🔮 Yapay Zeka Sınıflandırması")
        st.metric(label="Tahmin Edilen Ana Tür", value=en_yuksek_tur, delta=f"%{en_yuksek_guven} Güven")
        
        # Grafik renklerini de koyu temaya ve yeşil tonlarına uygun ayarlıyoruz
        fig_olasilik = px.bar(
            tahmin_df.head(4), x='Güven Oranı (%)', y='Tür', 
            orientation='h', color='Güven Oranı (%)',
            title="Modelin Güven Dağılımı (İlk 4 Tür)",
            color_continuous_scale=['#121212', "#69DFFD"] # Siyah ve Spotify Yeşili geçişi
        )
        fig_olasilik.update_layout(
            yaxis={'categoryorder':'total ascending'},
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#FFFFFF'
        )
        st.plotly_chart(fig_olasilik, use_container_width=True)
        
    with sag_sutun:
       
        st.subheader("🎭 Şarkının Psikolojik Duygu Analizi")
        tempo = sarki_verisi['tempo']
        enerji = sarki_verisi['rms_mean']
        
        if tempo > 115 and enerji > 0.13:
            duygu = "🔥 Yüksek Enerjili / Coşkulu / Mutlu"
            aciklama = "Bu şarkının ritmi ve dinamizmi oldukça yüksek. Dinleyicide motivasyon artıran, neşeli veya coşkulu hisler uyandırır."
        elif tempo <= 115 and enerji <= 0.11:
            duygu = "🍂 Sakin / Melankolik / Üzgün"
            aciklama = "Düşük tempo ve daha hafif ses genliği (RMS). Şarkı dinlendirici, hüzünlü ya da derin düşüncelere sevk eden bir yapıya sahip."
        else:
            duygu = "⚖️ Dengeli / Akıcı / Pozitif"
            aciklama = "Ritim ve enerji tam kıvamında. Ne yorucu bir hızda ne de çok yavaş; günlük odaklanma ve rahatlama için ideal bir parça."
            
        st.info(f"**Tahmin Edilen Atmosfer:** {duygu}\n\n*{aciklama}*")
        
        
        st.subheader("🤝 Benzer Tür Önerileri")
        ikinci_tur = tahmin_df.iloc[1]['Tür']
        ucuncu_tur = tahmin_df.iloc[2]['Tür']
        
        st.success(f"Yapay zeka analizine göre bu şarkı şu türlere de yakınlık gösteriyor:\n"
                   f"- 🎸 **{ikinci_tur}** (Alternatif Seçenek)\n"
                   f"- 🎷 **{ucuncu_tur}** (Akustik Benzerlik)")


    st.markdown("---")
    st.subheader("📊 Ses Dalgalarının Akustik Parmak İzi")
    
    teknik_ozellikler = pd.DataFrame({
        'Metrik': ['Tempo (BPM)', 'Enerji Seviyesi (RMS x 500)', 'Ses Parlaklığı (Spectral Centroid / 25)'],
        'Skor': [tempo, sarki_verisi['rms_mean'] * 500, sarki_verisi['spectral_centroid_mean'] / 25]
    })
    
    fig_radar = px.line_polar(
        teknik_ozellikler, r='Skor', theta='Metrik', 
        line_close=True, title="Şarkının Teknik Karakter Grafiği",
        template="plotly_dark"
    )
    
    fig_radar.update_traces(line_color="#09F55C", fill='toself', fillcolor='rgba(29, 185, 84, 0.2)')
    st.plotly_chart(fig_radar, use_container_width=True)
    
  
    st.markdown("---")
    st.subheader(f"🎧 Keşfet: En İyi {en_yuksek_tur} Şarkıları")
    st.write(f"Sistemimizin tahmin ettiği **{en_yuksek_tur}** türüne ait veri setindeki diğer popüler örneklerden bazıları:")
    
    ornek_oneriler = df[df['label'] == en_yuksek_tur.lower()]['filename'].dropna().unique()
    onerilen_sarkilar = [sarki for sarki in ornek_oneriler if sarki != secilen_sarki][:3]
    
    kol1, kol2, kol3 = st.columns(3)
    sutunlar = [kol1, kol2, kol3]
    for i, sarki_adi in enumerate(onerilen_sarkilar):
        with sutunlar[i]:
            st.code(f"🎵 Şarkı Kod Adı: {sarki_adi}", language="text")
            st.caption(f"Bu parçanın akustik yapısı da mevcut şarkınızla yüksek benzerlik taşımaktadır.")
else:
    st.info("💡 Sol taraftaki menüden bir şarkı seçip 'Yapay Zeka Analizini Başlat' butonuna basarak sonuçları görebilirsiniz.")