import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix

# ==========================================
# 1. REALİSTİK DATASETİN YARADILMASI (5000 sətir)
# ==========================================
np.random.seed(42)
n_samples = 5000

regionlar = ['Bakı', 'Abşeron', 'Sumqayıt', 'Gəncə', 'Lənkəran', 'Şəki', 'Quba', 'Naxçıvan']
mekteb_novleri = ['Lisey', 'Orta Məktəb', 'Gimnaziya']
valideyn_tehsili = ['Orta', 'Orta İxtisas', 'Ali']

data = {
    'Telebe_ID': range(10001, 10001 + n_samples),
    'Region': np.random.choice(regionlar, n_samples, p=[0.30, 0.12, 0.10, 0.12, 0.09, 0.09, 0.09, 0.09]),
    'Mekteb_Novu': np.random.choice(mekteb_novleri, n_samples, p=[0.20, 0.65, 0.15]),
    'Davamiyyet_Faizi': np.clip(np.random.normal(84, 12, n_samples), 40, 100).round(1),
    'Evvelki_Orta_Bal': np.clip(np.random.normal(68, 16, n_samples), 20, 100).round(1),
    'Reqemsal_Resurs_Saati': np.clip(np.random.exponential(6, n_samples), 0, 25).round(1), # Həftəlik saat
    'Elave_Kurs': np.random.choice([0, 1], n_samples, p=[0.55, 0.45]),
    'Valideyn_Tehsili': np.random.choice(valideyn_tehsili, n_samples, p=[0.40, 0.30, 0.30]),
    'Internet_Keyfiyyeti': np.random.randint(1, 6, n_samples) # 1-dən 5-ə qədər
}

df = pd.DataFrame(data)

# Hədəf dəyişənin (Kesilme_Riski: 1 = Risk var, 0 = Uğurlu) məntiqi formalaşdırılması
risk_ehtimali = (
    (100 - df['Davamiyyet_Faizi']) * 0.03 +
    (100 - df['Evvelki_Orta_Bal']) * 0.035 +
    (10 - np.minimum(df['Reqemsal_Resurs_Saati'], 10)) * 0.08 -
    df['Elave_Kurs'] * 0.45 -
    (df['Mekteb_Novu'] != 'Orta Məktəb').astype(int) * 0.25 +
    np.random.normal(0, 0.6, n_samples)
)

# Ehtimalı 0 və 1 arasına sıxışdırıb hədəf sütunu yaradırıq
df['Kesilme_Riski'] = (risk_ehtimali > np.percentile(risk_ehtimali, 72)).astype(int)

# CSV kimi yadda saxlayaq (GitHub və ya Power BI üçün istifadə edə bilərsiniz)
df.to_csv('tehsil_datasi.csv', index=False, encoding='utf-8-sig')
print("✅ 'tehsil_datasi.csv' faylı uğurla yaradıldı! Sətir sayı:", len(df))

# ==========================================
# 2. FEATURE ENGINEERING (Yeni Əlamətlər)
# ==========================================
# Datatonlarda münsiflərin ən çox diqqət yetirdiyi hissə:
df['Aktivlik_Indeksi'] = (df['Davamiyyet_Faizi'] * 0.6) + (df['Reqemsal_Resurs_Saati'] * 1.6)
df['Bal_Davamiyyet_Nisbeti'] = df['Evvelki_Orta_Bal'] / (df['Davamiyyet_Faizi'] + 1)

# ==========================================
# 3. DATA PREPROCESSING (Hazırlıq)
# ==========================================
X = df.drop(['Telebe_ID', 'Kesilme_Riski'], axis=1)
y = df['Kesilme_Riski']

# Kateqorik sütunların rəqəmə çevrilməsi
le_dict = {}
for col in ['Region', 'Mekteb_Novu', 'Valideyn_Tehsili']:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    le_dict[col] = le

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 4. MODELİN QURULMASI VƏ QİYMƏTLƏNDİRİLMƏSİ
# ==========================================
model = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

print("\n--- MODEL NƏTİCƏLƏRİ ---")
print(f"Dəqiqlik (Accuracy): {accuracy_score(y_test, y_pred):.2%}")
print(f"ROC-AUC Göstəricisi: {roc_auc_score(y_test, y_proba):.3f}")
print("\nKlassifikasiya Hesabatı:\n", classification_report(y_test, y_pred))

# ==========================================
# 5. VİZUALLAŞDIRMA (Qrafiklərin yadda saxlanması)
# ==========================================
sns.set_theme(style="whitegrid")

# Qrafik 1: Regionlar üzrə kəsilmə riski faizi
plt.figure(figsize=(10, 5))
region_risk = df.groupby('Region')['Kesilme_Riski'].mean().sort_values(ascending=False) * 100
sns.barplot(x=region_risk.index, y=region_risk.values, palette='viridis')
plt.title('Regionlar üzrə Tələbələrin Kəsilmə Riski (%)', fontsize=13, fontweight='bold')
plt.ylabel('Risk Faizi (%)')
plt.xlabel('Region')
plt.tight_layout()
plt.savefig('regionlar_uzre_risk.png', dpi=300)
plt.close()

# Qrafik 2: Ən vacib faktorlar (Feature Importance)
plt.figure(figsize=(10, 6))
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
importances.plot(kind='barh', color='#2ecc71')
plt.title('Tələbə Uğuruna Təsir Edən Əsas Faktorlar', fontsize=13, fontweight='bold')
plt.xlabel('Əhəmiyyət Dərəcəsi')
plt.tight_layout()
plt.savefig('esas_faktorlar.png', dpi=300)
plt.close()

# Qrafik 3: Davamiyyət və Əvvəlki Balın Riskə Təsiri
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df.sample(600, random_state=42),
    x='Davamiyyet_Faizi',
    y='Evvelki_Orta_Bal',
    hue='Kesilme_Riski',
    palette={0: '#3498db', 1: '#e74c3c'},
    alpha=0.75
)
plt.title('Davamiyyət və Orta Balın Kəsilmə Riski ilə Əlaqəsi', fontsize=13, fontweight='bold')
plt.xlabel('Davamiyyət (%)')
plt.ylabel('Əvvəlki Orta Bal')
plt.legend(title='Risk Statusu (1=Riskli)')
plt.tight_layout()
plt.savefig('davamiyyet_bal_elaqesi.png', dpi=300)
plt.close()
