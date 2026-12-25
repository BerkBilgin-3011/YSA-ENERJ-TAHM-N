# Değerlendirme Soruları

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
