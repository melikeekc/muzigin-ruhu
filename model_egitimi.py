
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("1. Adım: Veri seti yükleniyor...")
df = pd.read_csv('features_30_sec.csv')

print("2. Adım: Veriler temizleniyor ve ayrıştırılıyor...")
# Modelin kafasını karıştıracak metinsel 'filename' ve gereksiz 'length' sütunlarını atıyoruz
X = df.drop(columns=['filename', 'length', 'label'])
y = df['label'] # Hedefimiz müzik türünü (label) tahmin etmek

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)


X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print("3. Adım: Sayısal veriler standartlaştırılıyor...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("4. Adım: Yapay Zeka (Random Forest) eğitiliyor...")

# yapay zeka modeli olusuyor
model = RandomForestClassifier(n_estimators=200, random_state=42)
# modelin egitildigi kısım
model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"🎉 Model Başarıyla Eğitildi! Test Doğruluk Oranı: %{acc * 100:.2f}")

print("5. Adım: Model ve araçlar web sitesinde kullanılmak üzere kaydediliyor...")

# egitilmis yapay zekayı dosyaya kaydediyoruz
joblib.dump(model, 'music_genre_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')

print("✅ İşlem tamamlandı! Artık web sitesi adımına geçebilirsiniz.")