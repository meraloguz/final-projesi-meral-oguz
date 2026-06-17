import pandas as pd
import numpy as np
import streamlit as st
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Sayfa Ayarları
st.set_page_config(page_title="Telco Churn Karar Destek", layout="wide")
st.title("📊 Telco Müşteri Kaybı (Churn) Tahmin ve Karar Destek Sistemi")
st.write("Bu sistem, yapay zeka kullanarak müşterilerinizin firmadan ayrılma riskini tahmin eder ve nedenlerini açıklar.")

# Veriyi Yükleme ve Eğitme (Arka Planda Hızlıca Çalışır)
@st.cache_data
def veri_hazirla():
    df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df.drop(['customerID'], axis=1, inplace=True)
    df['TotalCharges'] = df['TotalCharges'].replace(" ", np.nan)
    df.dropna(inplace=True)
    df['TotalCharges'] = df['TotalCharges'].astype(float)
    
    # Kategorik dönüşüm haritasını saklayalım
    le_dict = {}
    kategorik = df.select_dtypes(include=['object']).columns
    for sutun in kategorik:
        le = LabelEncoder()
        df[sutun] = le.fit_transform(df[sutun])
        le_dict[sutun] = le
        
    return df, le_dict

df, le_dict = veri_hazirla()
X = df.drop('Churn', axis=1)
y = df['Churn']

# Modeli Eğitme
@st.cache_resource
def model_egit(X, y):
    rf = RandomForestClassifier(random_state=42, n_estimators=100)
    rf.fit(X, y)
    explainer = shap.TreeExplainer(rf)
    return rf, explainer

model, explainer = model_egit(X, y)

# Yan Menü (Kullanıcı Girişleri)
st.sidebar.header("👤 Müşteri Bilgilerini Giriniz")
kullanici_verisi = {}

# Basit giriş butonları oluşturuyoruz
kullanici_verisi['Contract'] = st.sidebar.selectbox("Sözleşme Türü", ["Month-to-month", "One year", "Two year"])
kullanici_verisi['MonthlyCharges'] = st.sidebar.slider("Aylık Ödeme Tutarı ($)", 18.0, 120.0, 65.0)
kullanici_verisi['TotalCharges'] = st.sidebar.slider("Toplam Ödeme Tutarı ($)", 18.0, 8600.0, 1500.0)
kullanici_verisi['InternetService'] = st.sidebar.selectbox("İnternet Hizmeti", ["Fiber optic", "DSL", "No"])
kullanici_verisi['TechSupport'] = st.sidebar.selectbox("Teknik Destek Hizmeti", ["No", "Yes", "No internet service"])
kullanici_verisi['OnlineSecurity'] = st.sidebar.selectbox("Çevrimiçi Güvenlik", ["No", "Yes", "No internet service"])

# Diğer sütunları varsayılan ortalama değerlerle dolduralım (Arayüz kalabalık olmasın diye)
for sutun in X.columns:
    if sutun not in kullanici_verisi:
        kullanici_verisi[sutun] = df[sutun].mode()[0] if sutun in le_dict else df[sutun].mean()

# Girişleri DataFrame yapma ve sayısal kodlama
input_df = pd.DataFrame([kullanici_verisi])[X.columns]
for sutun in le_dict:
    try:
        input_df[sutun] = le_dict[sutun].transform(input_df[sutun])
    except:
        input_df[sutun] = 0

# TAHMİN BUTONU VE SONUÇLAR
if st.button("🔮 Müşteri Durumunu Analiz Et"):
    tahmin_olasiligi = model.predict_proba(input_df)[0][1]
    tahmin_sinifi = model.predict(input_df)[0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Analiz Sonucu")
        if tahmin_sinifi == 1:
            st.error(f"⚠️ Risk Yüksek: Bu müşterinin firmayı terk etme olasılığı %{tahmin_olasiligi*100:.1f}")
        else:
            st.success(f"✅ Risk Düşük: Müşterinin firmada kalma olasılığı %{(1-tahmin_olasiligi)*100:.1f}")
            
    with col2:
        st.subheader("🤖 Açıklanabilir Yapay Zeka (SHAP) Analizi")
        st.write("Aşağıdaki grafik, modelin bu kararı verirken hangi müşteri özelliğinden ne kadar etkilendiğini gösterir:")
        
        # SHAP Değerlerini Hesaplama ve Çizdirme
        shap_values = explainer.shap_values(input_df)
        
        fig, ax = plt.subplots()
        # Sadece churn sınıfına ait değerleri çiziyoruz
        shap.bar_plot(shap_values[0][:, 1] if isinstance(shap_values, list) else shap_values[0], 
                      feature_names=X.columns, max_display=5, show=False)
        st.pyplot(fig)