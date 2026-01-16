import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- PRAKTEK KLASIFIKASI ---
# Kasus: Menebak apakah seseorang punya tingkat Stress TINGGI atau BIASA.
# Klasifikasi = Outputnya pilihan (A atau B), bukan angka kontinu.

# 1. BACA DATA
df = pd.read_csv("Mental_Health_and_Social_Media_Balance_Dataset.csv")

# 2. BERSIH-BERSIH (PREPROCESSING PEMULA)
# Karena pemula, saya hindari kolom tulisan (Gender, Platform) biar gak ribet.
# saya pake kolom angka aja.
fitur_angka = ['Age', 'Daily_Screen_Time(hrs)', 'Sleep_Quality(1-10)', 
               'Days_Without_Social_Media', 'Exercise_Frequency(week)', 
               'Happiness_Index(1-10)']

# Target saya: Stress Level.
# saya bikin aturan simpel: Kalau > 5 itu "Stress Tinggi" (1), sisanya "Biasa" (0)
def kategori_stress(nilai):
    if nilai > 5:
        return 1 # Stress Tinggi
    else:
        return 0 # Biasa Aja

# Bikin kolom baru hasil konversi tadi
df['Status_Stress'] = df['Stress_Level(1-10)'].apply(kategori_stress)

X = df[fitur_angka]
y = df['Status_Stress'] # Ini target klasifikasinya (0 atau 1)

# 3. BAGI DATA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. LATIH MODEL
# Pake 'LogisticRegression' -> Algoritma klasik buat klasifikasi ya/tidak.
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. EVALUASI
prediksi = model.predict(X_test)
akurasi = accuracy_score(y_test, prediksi)

print(f"\nAkurasi tebakan komputer: {akurasi * 100}%")