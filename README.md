# YOLOv8 Tabanlı İş Güvenliği Denetim Sistemi

Mersin Üniversitesi Bilgi Sistemleri ve Teknolojileri Bölümü Dönem Projesi.

## Proje Tanımı
Bu proje, şantiye ve endüstriyel alanlarda baret ve yelek ihlallerini yapay zeka desteğiyle otonom olarak tespit etmek amacıyla geliştirilmiştir. YOLOv8 mimarisi kullanılarak eğitilen model, Streamlit arayüzü ve entegre edilen "Frame Skipping" teknolojisi sayesinde donma olmadan gerçek zamanlı (Real-time) analiz yapabilmektedir.

## Geliştiriciler (Hazırlayanlar)
* **Alaa Khalaf** 
* **Jood Alali**

## Teknolojik Altyapı
* **Yazılım Dili:** Python
* **Yapay Zeka Mimarisi:** YOLOv8 (Ultralytics)
* **Web Arayüzü:** Streamlit Dashboard
* **Görüntü İşleme:** OpenCV

## Model Performansı
* **mAP50 Doğruluk Oranı:** %94.2
* **İnferans Hızı:** ~15ms

## Proje Klasör Yapısı
* `app.py` - Sistemin ana kaynak kodu ve Streamlit arayüzü.
* `best.pt` - %94.2 başarı oranına sahip eğitilmiş model ağırlıkları.
* `dataset.yaml` - Veri seti sınıf ve yol yapılandırma dosyası.
* `README.md` - Proje tanıtım ve açıklama dosyası.
