# YSA Enerji Tahmin Quiz

## Projenin Amacı
Akıllı ev sisteminde ortam sıcaklığı, evdeki kişi sayısı, aktif cihaz sayısı ve ortalama
cihaz kullanım süresinden günlük enerji tüketimini (kWh) tahmin etmek.

## Veri Seti
1000 satırlık sentetik veri (`enerji_veri_seti.csv`). Tüketim formülü:

`3 + 0.30*|sıcaklık-22| + 1.2*kişi + 0.4*cihaz + 0.12*cihaz*süre + N(0,1)`

Veri %80 eğitim, %20 test olarak ayrıldı. Özellikler ve hedef, yalnızca eğitim verisine
fit edilen `StandardScaler` ile ölçeklendi. Test metrikleri kWh cinsine geri çevrilerek hesaplandı.

## Model Mimarisi
Giriş (4) → Dense 64 (ReLU) → Dense 32 (ReLU) → Dense 16 (ReLU) → Dense 1 (Linear)

Toplam parametre: 2945

## Kayıp Fonksiyonları ve Eğitim
İki model de aynı başlangıç ağırlıkları ve aynı veriyle eğitildi: biri **MSE**, diğeri **MAE**.
Adam (learning rate 0.001), 20 epoch, batch size 32, validation split 0.20.

## Model Karşılaştırması (Test Verisi)
|  | MSE | MAE | RMSE | R2 |
|---|---|---|---|---|
| MSE Modeli | 1.4361 | 0.9497 | 1.1984 | 0.9718 |
| MAE Modeli | 1.623 | 1.0346 | 1.274 | 0.9682 |

MSE Modeli daha başarılıdır: test RMSE değeri 1.198 kWh (MAE Modeli: 1.274 kWh), R² değeri 0.9718 (MAE Modeli: 0.9682). MAE değerleri: MSE Modeli 0.950 kWh, MAE Modeli 1.035 kWh.

![Kayıp grafikleri](kayip_grafikleri.png)
![Gerçek ve tahmin](gercek_tahmin.png)

## Kaydedilen Modelle Senaryo Tahminleri
|  | sicaklik_C | kisi_sayisi | aktif_cihaz_sayisi | ort_kullanim_suresi_saat | tahmin_kWh |
|---|---|---|---|---|---|
| Soğuk gün - 4 kişi | 5 | 4 | 8 | 6 | 21.76 |
| Ilık gün - 1 kişi | 22 | 1 | 3 | 2 | 6.74 |
| Sıcak gün - yoğun kullanım | 36 | 6 | 14 | 10 | 36.09 |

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
