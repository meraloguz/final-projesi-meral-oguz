# Proje Önerisi

### Seçilen Görev Numarası
Açıklanabilir Makine Öğrenmesi Karar Destek Ürünü (Seçenek 3)

### Ürünün Adı
Telco Customer Churn (Müşteri Kaybı) Tahmin ve Karar Destek Sistemi

### Çözülecek Problem
Telekomünikasyon sektöründe firmaların karşılaştığı en büyük problemlerden biri müşterilerin hizmet almayı bırakması (churn/müşteri kaybı) durumudur. Bu projede, hangi müşterilerin firmayı terk etme eğiliminde olduğu önceden tahmin edilerek müşteri kaybı oranının düşürülmesi ve şirketlerin finansal zararlarının önlenmesi amaçlanmaktadır.

### Hedef Kullanıcı
Telekomünikasyon şirketlerinin müşteri ilişkileri (CRM) ekipleri, veri analistleri, pazarlama yöneticileri ve müşteri tutundurma departmanları.

### Kullanılacak Veri veya Bilgi Kaynakları
Kaggle platformu üzerinde açık erişimli olarak sunulan, 7043 müşteriye ait demografik bilgileri, hesap hareketlerini ve aldıkları hizmet türlerini içeren "Telco Customer Churn" veri seti (WA_Fn-UseC_-Telco-Customer-Churn.csv).

### Kullanılması Planlanan Teknolojiler
- **Programlama Dili:** Python
- **Veri Analizi ve Düzenleme:** Pandas, NumPy
- **Makine Öğrenmesi Modelleri:** Logistic Regression, Random Forest (Scikit-Learn)
- **Açıklanabilir Yapay Zekâ (XAI):** SHAP (SHapley Additive exPlanations)
- **Kullanıcı Arayüzü:** Streamlit (Web Tabanlı Etkileşimli Arayüz)
- **Sürüm Kontrolü ve Proje Yönetimi:** GitHub (Issues ve Projects)

### Beklenen Ürün Çıktısı
Kullanıcının web arayüzü üzerinden müşteri bilgilerini (sözleşme türü, aylık ödeme tutarı, internet hizmeti tipi vb.) girdiğinde, modelin o müşterinin firmadan ayrılıp ayrılmayacağını yüzde cinsinden tahmin ettiği ve SHAP grafikleriyle bu tahminin nedenlerini ("Hangi özellik tahmini ne kadar etkiledi?") kullanıcıya görsel olarak açıkladığı çalışan bir karar destek web uygulaması.

### Ürünün Diğer Çalışmalardan Ayrılan Yönü
Bu uygulama, geleneksel makine öğrenmesi modelleri gibi sadece "Ayrılacak" veya "Kalacak" şeklinde kapalı kutu (black-box) bir tahmin üretmekle kalmaz. Gelişmiş açıklanabilir yapay zekâ (SHAP) entegrasyonu sayesinde her bir tahmin için kök neden analizi sunar. Böylece karar vericiler, müşteriyi elde tutmak için tam olarak hangi aksiyonu (fiyat indirimi, sözleşme yenileme vb.) almaları gerektiğini net bir şekilde görerek stratejik adımlar atabilirler.
