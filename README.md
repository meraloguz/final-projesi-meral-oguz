# Telco Müşteri Kaybı (Churn) Tahmin ve Karar Destek Sistemi

## Problem Tanımı
Telekomünikasyon sektöründe müşterilerin firmadan ayrılma (churn) eğilimleri, şirketler için büyük bir finansal kayba yol açmaktadır. Bu projenin amacı, müşteri verilerini analiz ederek hangi müşterilerin aboneliklerini iptal etme riski taşıdığını önceden tahmin etmek ve şirketlerin kayıpları önlemek adına proaktif kararlar almasını sağlamaktır.

## Hedef Kullanıcı
- Telekomünikasyon şirketlerinin müşteri ilişkileri (CRM) ekipleri
- Veri analistleri ve yöneticiler
- Müşteri elde tutma (Retention) departmanları

## Çözümün Kısa Açıklaması
Geliştirilen bu sistem, yapay zeka tabanlı bir Makine Öğrenmesi (Random Forest) modeli kullanarak müşterilerin firmadan ayrılma riskini tahmin eder. Sadece tahminle kalmayıp, SHAP (Shapley Additive exPlanations) açıklanabilir yapay zeka altyapısını kullanarak modelin bu karara varırken hangi müşteri özelliğinden (İnternet hizmeti, sözleşme türü, aylık ödeme vb.) ne kadar etkilendiğini şeffaf bir şekilde grafiklerle açıklar.

## Kullanılan Teknolojiler
- **Programlama Dili:** Python
- **Arayüz Geliştirme:** Streamlit
- **Makine Öğrenmesi ve Analiz:** Scikit-learn, Pandas, NumPy
- **Açıklanabilir Yapay Zeka (XAI):** SHAP
- **Veri Görselleştirme:** Matplotlib

## Sistem Mimarisi veya İş Akışı
1. **Veri Girişi:** Kullanıcı web arayüzü üzerinden müşteriye ait sözleşme türü, ödeme tutarları ve aldığı hizmetleri girer.
2. **Model Tahmini:** Arka planda çalışan eğitilmiş Random Forest modeli, verileri işleyerek "Risk Yüksek" veya "Risk Düşük" sonucunu üretir.
3. **XAI (SHAP) Analizi:** Modelin tahmini SHAP kütüphanesine aktarılarak her bir özelliğin tahmine olan pozitif/negatif katkısı hesaplanır.
4. **Görselleştirme:** Sonuçlar ve SHAP bar grafiği anlık olarak Streamlit arayüzünde kullanıcıya sunulur.

## Kurulum Adımları
Projeyi yerel bilgisayarınızda çalıştırmak için aşağıdaki adımları takip edebilirsiniz:

1. Bu depoyu bilgisayarınıza indirin.
2. Gerekli kütüphaneleri yükleyin:
```bash
   pip install streamlit pandas scikit-learn shap matplotlib
