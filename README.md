<div align="center">

# 🦠 COVID-19 Hybrid AI — Klinik Risk Analiz Sistemi
### Makine Öğrenmesi Topluluk Modelleri ve Kural Tabanlı Tıbbi Semptom Skorlamasını Birleştiren Karar Destek Uygulaması

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost & Sklearn](https://img.shields.io/badge/ML-XGBoost_%7C_Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](#-kullan%C4%B1lan-modeller-ve-de%C4%9Ferlendirme)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](#%EF%B8%8F-h%C4%B1zl%C4%B1-kurulum-ve-%C3%A7al%C4%B1%C5%9Ft%C4%B1rma)
[![Architecture](https://img.shields.io/badge/Engine-Hybrid_AI_(ML_%2B_Rule)-8B5CF6?style=for-the-badge)](#-hybrid-karar-mimarisi-nas%C4%B1l-%C3%A7al%C4%B1%C5%9F%C4%B1r)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

</div>

---

## 📌 Proje Özeti

Bu proje, kullanıcıların demografik bilgilerine (**yaş grubu, cinsiyet**) ve **9 klinik belirtiye** (*ateş, yorgunluk, kuru öksürük, nefes darlığı, boğaz ağrısı, vücut ağrıları, burun tıkanıklığı, burun akıntısı, ishal*) dayanarak COVID-19 olasılığını hesaplayan bir **Hybrid Yapay Zekâ** karar destek sistemidir.

Salt istatistiksel modellerin kritik semptomları (ör. *nefes darlığı + yüksek ateş*) düşük ağırlıklandırma riskini önlemek amacıyla **Makine Öğrenmesi (ML)** olasılık çıktısı ile **Kural Tabanlı (Rule-Based)** klinik ağırlık motoru tek bir hibrit skorda birleştirilmiştir.

---

## 🧠 Hybrid Karar Mimarisi Nasıl Çalışır?

```mermaid
flowchart LR
    A["Kullanıcı Girdisi\n9 Klinik Semptom +\nYaş & Cinsiyet (One-Hot)"] --> B["Ön İşleme\nStandardScaler &\nÖzellik Hizalama"]
    B --> C["1. ML Modeli (%60)\nEğitilmiş Sınıflandırıcı\nOlasılık Tahmini"]
    A --> D["2. Kural Motoru (%40)\nKritik Belirti & Çoklu\nSemptom Ağırlıklandırma"]
    C --> E["Hybrid Karar Katmanı\n0.60 × ML + 0.40 × Rule"]
    D --> E
    E --> F["Streamlit Arayüzü\nRisk Yüzdesi, Görsel Grafik\n& Klinik Uyarı Yorumu"]
```

1. **Makine Öğrenmesi Katmanı (`model.pkl` & `scaler.pkl`):** Veri sızıntısı (*data leakage*) temizlenmiş veri seti üzerinde eğitilen modeller (`Logistic Regression`, `Random Forest`, `XGBoost`) arasından en yüksek doğruluk veren model seçilerek olasılık skoru üretilir.
2. **Kural Tabanlı Klinik Katman:** Semptom yoğunluğu ve hayati risk taşıyan belirtiler (*nefes darlığı vb.*) kural tabanlı olarak değerlendirilir.
3. **Hibrit Füzyon Denklemi:**
   ```text
   Final Risk Skoru = (0.60 × ML Olasılığı) + (0.40 × Kural Tabanlı Skor)
   ```
   *Kritik semptom kombinasyonlarında güvenlik eşiği devreye girerek doğrudan yüksek risk uyarısı üretir.*

---

## 📊 Kullanılan Modeller ve Değerlendirme

`notebook.ipynb` eğitim sürecinde aşağıdaki sınıflandırma algoritmaları **Accuracy Score**, **Confusion Matrix** ve **Classification Report (Precision, Recall, F1-Score)** metrikleriyle karşılaştırılmıştır:

- **Logistic Regression** *(Temel doğrusal referans modeli)*
- **Random Forest Classifier** *(Torbalama / Bagging tabanlı ağaç topluluğu)*
- **XGBoost Classifier** *(Gradient Boosting tabanlı yüksek performanslı model)*

---

## 📁 Proje Yapısı

```text
ML-covid19-hasta-tahmini/
├── app.py               # İnteraktif Streamlit web uygulaması ve Hybrid karar motoru
├── notebook.ipynb       # Veri temizleme, EDA, model eğitimi ve karşılaştırma defteri
├── model.pkl            # Serileştirilmiş en iyi makine öğrenmesi modeli
├── scaler.pkl           # Özellik ölçekleyici (StandardScaler)
├── features.pkl         # Model girdi öznitelik şeması
├── Cleaned-Data.csv     # Ön işlenmiş eğitim ve test veri seti
├── requirements.txt     # Python kütüphane bağımlılıkları
├── LICENSE              # MIT Lisansı
└── README.md            # Proje dokümantasyonu
```

---

## ⚙️ Hızlı Kurulum ve Çalıştırma

```bash
git clone https://github.com/mugoexe/ML-covid19-hasta-tahmini.git
cd ML-covid19-hasta-tahmini

pip install -r requirements.txt
streamlit run app.py
```

Komut çalıştırıldığında uygulama tarayıcınızda otomatik olarak (`http://localhost:8501`) açılır.

---

> **⚠️ Tıbbi Yasal Uyarı:** Bu yazılım yalnızca **yapay zekâ ve veri bilimi mühendisliği** kapsamında karar destek/tahmin simülasyonu amacıyla geliştirilmiştir; tıbbi teşhis yerine geçmez. Sağlık sorunlarınız için mutlaka uzman bir sağlık kuruluşuna başvurunuz.
