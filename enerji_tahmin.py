"""Akıllı evde günlük enerji tüketimi (kWh) tahmini - Yapay Sinir Ağı (Keras)."""
import os
import zipfile

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

SEED = 42
keras.utils.set_random_seed(SEED)

OZELLIKLER = ["sicaklik_C", "kisi_sayisi", "aktif_cihaz_sayisi", "ort_kullanim_suresi_saat"]
HEDEF = "gunluk_tuketim_kWh"

# ---------------- 2. Sentetik veri seti ----------------
rng = np.random.default_rng(SEED)
N = 1000
sicaklik = rng.uniform(0, 40, N).round(1)
kisi = rng.integers(1, 7, N)
cihaz = rng.integers(1, 16, N)
sure = rng.uniform(0.5, 12, N).round(1)

tuketim = (
    3.0                              # sabit (bekleme) tüketimi
    + 0.30 * np.abs(sicaklik - 22)   # 22 °C'den uzaklaştıkça ısıtma/soğutma artar
    + 1.20 * kisi                    # her kişinin katkısı
    + 0.40 * cihaz                   # her cihazın katkısı
    + 0.12 * cihaz * sure            # cihaz sayısı x kullanım süresi
    + rng.normal(0, 1.0, N)          # rastgele küçük sapmalar
).round(2)

df = pd.DataFrame(dict(zip(OZELLIKLER + [HEDEF], [sicaklik, kisi, cihaz, sure, tuketim])))
df.to_csv("enerji_veri_seti.csv", index=False)

# ---------------- 3. Veri ön işleme ----------------
df = pd.read_csv("enerji_veri_seti.csv")
print(df.head())
print("\nEksik veri sayıları:\n", df.isnull().sum())
df = df.dropna()

X = df[OZELLIKLER].values   # bağımsız değişkenler
y = df[[HEDEF]].values      # bağımlı değişken

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)

# Ölçekleyiciler yalnızca eğitim verisine fit edilir (veri sızıntısını önler).
x_scaler = StandardScaler().fit(X_train)
y_scaler = StandardScaler().fit(y_train)
X_train_s, X_test_s = x_scaler.transform(X_train), x_scaler.transform(X_test)
y_train_s = y_scaler.transform(y_train)

# ---------------- 4. Model mimarisi ----------------
def model_olustur():
    return keras.Sequential([
        keras.Input(shape=(len(OZELLIKLER),)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="linear"),   # regresyon çıkışı
    ])

temel = model_olustur()
temel.summary()
print("Toplam parametre sayısı:", temel.count_params())
baslangic_agirliklari = temel.get_weights()

# ---------------- 5. Eğitim (MSE ve MAE) ----------------
modeller, gecmisler = {}, {}
for ad, kayip in [("MSE Modeli", "mse"), ("MAE Modeli", "mae")]:
    keras.utils.set_random_seed(SEED)              # aynı karıştırma sırası
    model = model_olustur()
    model.set_weights(baslangic_agirliklari)       # aynı başlangıç ağırlıkları
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss=kayip)
    print(f"\n--- {ad} eğitiliyor ---")
    gecmisler[ad] = model.fit(X_train_s, y_train_s, epochs=20, batch_size=32,
                              validation_split=0.20, verbose=2)
    modeller[ad] = model

# ---------------- 6. Performans değerlendirmesi ----------------
sonuclar, tahminler = {}, {}
for ad, model in modeller.items():
    y_pred = y_scaler.inverse_transform(model.predict(X_test_s, verbose=0))   # kWh
    mse = mean_squared_error(y_test, y_pred)
    sonuclar[ad] = {"MSE": mse, "MAE": mean_absolute_error(y_test, y_pred),
                    "RMSE": np.sqrt(mse), "R2": r2_score(y_test, y_pred)}
    tahminler[ad] = y_pred.ravel()

tablo = pd.DataFrame(sonuclar).T
print("\nTest sonuçları:\n", tablo.round(4))

# Eğitim / doğrulama kayıp grafikleri
fig, eksenler = plt.subplots(1, 2, figsize=(12, 4))
for eksen, (ad, g) in zip(eksenler, gecmisler.items()):
    eksen.plot(range(1, 21), g.history["loss"], label="Eğitim")
    eksen.plot(range(1, 21), g.history["val_loss"], label="Doğrulama")
    eksen.set(title=f"{ad} - Kayıp", xlabel="Epoch", ylabel="Kayıp (ölçekli hedef)")
    eksen.legend()
fig.tight_layout()
fig.savefig("kayip_grafikleri.png", dpi=150)
plt.show()

# Gerçek - tahmin karşılaştırması
fig, eksenler = plt.subplots(1, 2, figsize=(12, 5))
for eksen, (ad, y_pred) in zip(eksenler, tahminler.items()):
    eksen.scatter(y_test, y_pred, s=15, alpha=0.6)
    sinir = [y_test.min(), y_test.max()]
    eksen.plot(sinir, sinir, "r--", label="Kusursuz tahmin")
    eksen.set(title=ad, xlabel="Gerçek (kWh)", ylabel="Tahmin (kWh)")
    eksen.legend()
fig.tight_layout()
fig.savefig("gercek_tahmin.png", dpi=150)
plt.show()

# En başarılı model: iki modelde de ortak olan test RMSE değerine göre
en_iyi = tablo["RMSE"].idxmin()
diger = tablo.index.difference([en_iyi])[0]
aciklama = (
    f"{en_iyi} daha başarılıdır: test RMSE değeri {tablo.loc[en_iyi, 'RMSE']:.3f} kWh "
    f"({diger}: {tablo.loc[diger, 'RMSE']:.3f} kWh), R² değeri {tablo.loc[en_iyi, 'R2']:.4f} "
    f"({diger}: {tablo.loc[diger, 'R2']:.4f}). MAE değerleri: {en_iyi} "
    f"{tablo.loc[en_iyi, 'MAE']:.3f} kWh, {diger} {tablo.loc[diger, 'MAE']:.3f} kWh."
)
if tablo["MAE"].idxmin() != en_iyi:
    aciklama += (f" Not: MAE ölçütünde {diger} daha iyidir; seçim, büyük hataları daha "
                 "fazla cezalandıran RMSE'ye göre yapılmıştır.")
print("\n" + aciklama)

# ---------------- 7. Kaydetme ve yeniden kullanma ----------------
modeller[en_iyi].save("enerji_tahmin_modeli.keras")
joblib.dump({"x_scaler": x_scaler, "y_scaler": y_scaler}, "olcekleyici.pkl")

yuklenen_model = keras.models.load_model("enerji_tahmin_modeli.keras")
olcek = joblib.load("olcekleyici.pkl")

senaryolar = pd.DataFrame(
    [[5.0, 4, 8, 6.0],     # soğuk gün, kalabalık aile
     [22.0, 1, 3, 2.0],    # ılık gün, tek kişi
     [36.0, 6, 14, 10.0]], # sıcak gün, yoğun kullanım
    columns=OZELLIKLER,
    index=["Soğuk gün - 4 kişi", "Ilık gün - 1 kişi", "Sıcak gün - yoğun kullanım"],
)
girdi = olcek["x_scaler"].transform(senaryolar.values)
tahmin = olcek["y_scaler"].inverse_transform(yuklenen_model.predict(girdi, verbose=0))
senaryolar["tahmin_kWh"] = tahmin.ravel().round(2)
print("\nSenaryo tahminleri:\n", senaryolar.to_string())

# ---------------- README ve cevaplar ----------------
def md_tablo(t):
    satirlar = ["| " + " | ".join([""] + list(t.columns)) + " |",
                "|" + "---|" * (len(t.columns) + 1)]
    for ad, s in t.iterrows():
        satirlar.append("| " + " | ".join([str(ad)] + [f"{v:g}" for v in s]) + " |")
    return "\n".join(satirlar)

README = f"""# YSA Enerji Tahmin Quiz

## Projenin Amacı
Akıllı ev sisteminde ortam sıcaklığı, evdeki kişi sayısı, aktif cihaz sayısı ve ortalama
cihaz kullanım süresinden günlük enerji tüketimini (kWh) tahmin etmek.

## Veri Seti
{len(df)} satırlık sentetik veri (`enerji_veri_seti.csv`). Tüketim formülü:

`3 + 0.30*|sıcaklık-22| + 1.2*kişi + 0.4*cihaz + 0.12*cihaz*süre + N(0,1)`

Veri %80 eğitim, %20 test olarak ayrıldı. Özellikler ve hedef, yalnızca eğitim verisine
fit edilen `StandardScaler` ile ölçeklendi. Test metrikleri kWh cinsine geri çevrilerek hesaplandı.

## Model Mimarisi
Giriş (4) → Dense 64 (ReLU) → Dense 32 (ReLU) → Dense 16 (ReLU) → Dense 1 (Linear)

Toplam parametre: {temel.count_params()}

## Kayıp Fonksiyonları ve Eğitim
İki model de aynı başlangıç ağırlıkları ve aynı veriyle eğitildi: biri **MSE**, diğeri **MAE**.
Adam (learning rate 0.001), 20 epoch, batch size 32, validation split 0.20.

## Model Karşılaştırması (Test Verisi)
{md_tablo(tablo.round(4))}

{aciklama}

![Kayıp grafikleri](kayip_grafikleri.png)
![Gerçek ve tahmin](gercek_tahmin.png)

## Kaydedilen Modelle Senaryo Tahminleri
{md_tablo(senaryolar)}

## Dosyalar
- `enerji_tahmin.py`: kaynak kod
- `enerji_veri_seti.csv`: veri seti
- `enerji_tahmin_modeli.keras`: en başarılı model
- `olcekleyici.pkl`: ölçeklendirme nesneleri
- `DEGERLENDIRME_SORULARI.md`: soru cevapları

## Çalıştırma
```
pip install -r requirements.txt
python enerji_tahmin.py
```
"""

CEVAPLAR = """# Değerlendirme Soruları

**1. Bu problem neden bir regresyon problemidir?**
Tahmin edilen değer (günlük tüketim, kWh) sürekli ve sayısaldır. Sınıf veya kategori
tahmin edilmediği için problem sınıflandırma değil, regresyondur.

**2. MSE ve MAE kayıp fonksiyonları arasındaki fark nedir?**
MSE, hataların karelerinin ortalamasıdır; MAE ise hataların mutlak değerlerinin ortalamasıdır.
MSE'de hata büyüdükçe ceza karesel artar ve birimi hedefin karesidir (kWh²). MAE'de ceza
doğrusal artar, birimi hedefle aynıdır (kWh) ve aykırı değerlere karşı daha dayanıklıdır.

**3. Hangi kayıp fonksiyonu büyük tahmin hatalarına karşı daha duyarlıdır?**
MSE. Hatanın karesi alındığı için 10 birimlik hata 100, 1 birimlik hata 1 ceza alır.
MAE'de bu cezalar 10 ve 1'dir.

**4. Optimizer ve kayıp fonksiyonu arasındaki fark nedir?**
Kayıp fonksiyonu modelin ne kadar hata yaptığını ölçer. Optimizer (burada Adam) bu kaybı
azaltmak için, geri yayılımla hesaplanan gradyanları kullanarak ağırlıkları günceller.

**5. Modeli kaydetmenin ve yeniden yüklemenin avantajları nelerdir?**
Tekrar eğitim gerekmez, zaman ve işlem gücü tasarrufu sağlanır, aynı ağırlıklarla tutarlı
tahmin alınır, model başka bilgisayara veya uygulamaya taşınabilir. Doğru tahmin için
ölçekleyici de modelle birlikte saklanmalıdır.
"""

with open("README.md", "w", encoding="utf-8") as f:
    f.write(README)
with open("DEGERLENDIRME_SORULARI.md", "w", encoding="utf-8") as f:
    f.write(CEVAPLAR)
with open("requirements.txt", "w") as f:
    f.write("tensorflow\nnumpy\npandas\nscikit-learn\nmatplotlib\njoblib\n")

# Teslim dosyalarını tek zip'te topla
dosyalar = ["enerji_tahmin.py", "enerji_veri_seti.csv", "enerji_tahmin_modeli.keras",
            "olcekleyici.pkl", "kayip_grafikleri.png", "gercek_tahmin.png",
            "README.md", "DEGERLENDIRME_SORULARI.md", "requirements.txt"]
with zipfile.ZipFile("teslim.zip", "w") as z:
    for d in dosyalar:
        if os.path.exists(d):
            z.write(d)
print("\nBitti: teslim.zip hazır.")
