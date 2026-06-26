import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile

# 1. Gelişmiş Sayfa Ayarları ve Görsel Tema Tasarımı
st.set_page_config(page_title="Yapay Zeka İş Güvenliği", page_icon="🛡️", layout="wide")

# Modern ve Şık Arayüz İçin CSS Kodları
st.markdown("""
    <style>
    .main { background-color: #f1f5f9; }
    .stApp { background-color: #f1f5f9; }
    h1 { color: #0f172a; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; font-weight: 800; text-align: center; }
    div[data-testid="stBlock"] { background: white; padding: 25px; border-radius: 16px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -1px rgba(0,0,0,0.06); }
    .stMetric { background: #ffffff; padding: 15px; border-radius: 10px; box-shadow: inset 0 0 0 1px rgba(0,0,0,0.05); }
    footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)

# Üst Başlık ve Tanıtım Alanı
st.markdown("<h1>🛡️ Yapay Zeka Destekli İş Güvenliği Denetim Paneli</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #475569; font-size: 1.1rem; margin-bottom: 25px;'>YOLOv8 Modeli ile Gerçek Zamanlı Kask ve Yelek İhlal Tespiti</p>", unsafe_allow_html=True)
st.markdown("---")

# Proje Performans Göstergeleri (Metrics)
col_m1, col_m2, col_m3 = st.columns(3)
with col_m1:
    st.metric(label="📊 Model Doğruluğu (mAP50)", value="%94.2")
with col_m2:
    st.metric(label="⚡ Ortalama Tespit Hızı", value="~15 ms")
with col_m3:
    st.metric(label="🤖 Algoritma Mimarisi", value="YOLOv8x")

st.markdown("<br>", unsafe_allow_html=True)

# 2. YOLOv8 Modelinin Sistem Belleğine Yüklenmesi
@st.cache_resource
def load_model():
    return YOLO('best.pt')

model = load_model()

# Arayüzü Sol ve Sağ Panel Olarak İkiye Bölme
col1, col2 = st.columns([1, 1.6], gap="large")

with col1:
    st.markdown("### ⚙️ Kontrol Merkezi")
    # Veri kaynağı seçimi için radyo buton alanı
    source_radio = st.radio("Lütfen analiz yöntemini seçin:", ["📁 Fotoğraf Analizi", "🎥 Video Analizi (Real-time)"])
    st.markdown("---")

# 3. Sonuç Ekranı ve Yapay Zeka İşleme Alanı
with col2:
    st.markdown("### 📊 Analiz ve Algılama Sonuçları")

    if source_radio == "📁 Fotoğraf Analizi":
        uploaded_file = col1.file_uploader("Bir işçi fotoğrafı seçin", type=['jpg', 'jpeg', 'png'])
        if uploaded_file is not None:
            with st.spinner('Fotoğraf analiz ediliyor...'):
                img = Image.open(uploaded_file)
                results = model(img)
                for r in results:
                    st.image(r.plot(), caption="Fotoğraf Analiz Sonucu", use_column_width=True)
                st.success("🎯 Fotoğraf analizi başarıyla tamamlandı!")
        else:
            st.info("Sistemin çalışması için lütfen sol taraftan bir fotoğraf yükleyin.")

    elif source_radio == "🎥 Video Analizi (Real-time)":
        uploaded_video = col1.file_uploader("Analiz edilecek iş sahası videosunu yükleyin", type=['mp4', 'avi', 'mov'])
        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False) 
            tfile.write(uploaded_video.read())
            
            cap = cv2.VideoCapture(tfile.name)
            st_frame = st.empty() 
            
            st.warning("Video işleniyor, nesne tespiti anlık olarak aşağıda güncellenmektedir:")
            
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Performans optimizasyonu için her 4 karede bir analiz yapma
                if frame_count % 4 == 0:
                    # İşlemci yükünü hafifletmek adına kare boyutlandırma
                    frame_resized = cv2.resize(frame, (854, 480))
                    
                    # YOLOv8 modeli ile nesne konumlarının tahmin edilmesi
                    results = model(frame_resized, verbose=False, imgsz=416)
                    res_plotted = results[0].plot()
                    
                    # Renk formatının Streamlit entegrasyonu için RGB'ye çevrilmesi
                    res_plotted = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                    
                    # Çizilen karenin arayüzde anlık gösterimi
                    st_frame.image(res_plotted, channels="RGB", use_column_width=True)
                
                frame_count += 1
                
            cap.release()
            st.success("🎯 Video analizi başarıyla tamamlandı!")
        else:
            st.info("Sistemin çalışması için lütfen sol taraftan bir video dosyası (.mp4) yükleyin.")
