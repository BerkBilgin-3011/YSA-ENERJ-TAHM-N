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
Sonuçlar, `python enerji_tahmin.py` çalıştırıldığında bu dosyaya otomatik yazılır.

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
