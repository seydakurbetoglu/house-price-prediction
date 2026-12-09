[🇬🇧 English version](README.md)

# Konut Fiyat Tahmini: LightGBM + Ridge Birleşimi

Kaggle yarışması [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames, Iowa konut verisi) için regresyon hattı: veri temizleme, özellik mühendisliği, LightGBM ve Ridge modelleri ve ikisinin tek bir tahminde birleştirilmesi.

Veri Madenciliği dersi için üç kişilik grup projesi (Bitlis Eren Üniversitesi, 2025 bahar dönemi). Python, scikit-learn, LightGBM; Google Colab'da çalıştırıldı.

## İş akışı

Tüm adımlar [`house_price_prediction.ipynb`](house_price_prediction.ipynb) içinde:

1. **Aykırı değerler**: `GrLivArea > 4000` olup satış fiyatı düşük olan satırlar ile Id 1299 ve Id 524 çıkarıldı (1.460 → 1.458 eğitim satırı)
2. **Hedef değişken**: `SalePrice`'a `log1p` uygulandı
3. **Eksik değerler**: "özellik yok" anlamındaki kategorik sütunlar `None`, alan / adet sütunları 0, bazı kategorik sütunlar mod ile, `LotFrontage` mahalle medyanıyla dolduruldu
4. **Özellik mühendisliği**: `TotalSF`, `TotalBath`, `TotalPorchSF`, yaş özellikleri (`HouseAge`, `RemodAge`, `GarageAge`), ikili bayraklar (`HasPool`, `HasGarage`, `HasFireplace` vb.) ve `OverallQual × TotalSF` gibi etkileşim özellikleri
5. **Çarpıklık**: |çarpıklık| > 0,5 olan sayısal özelliklere `log1p` uygulandı
6. **Kodlama ve ölçekleme**: one-hot encoding (316 özellik), `RobustScaler`
7. **Modeller**: `LGBMRegressor` (`num_leaves=20`, `learning_rate=0.01`, `n_estimators=5000`, düzenlileştirme parametreleri) ve `RobustScaler` ile birlikte pipeline içinde `Ridge(alpha=15)`
8. **Birleştirme**: iki tahminin log uzayında basit 50 / 50 ortalaması, `expm1` ile geri dönüştürülüp `submission_tuned_blended.csv` dosyasına yazıldı

## Sonuçlar

Log dönüşümlü hedef üzerinde 5 katlı çapraz doğrulama (log ölçeğinde RMSE, yani yarışma metriği RMSLE):

| Model | CV RMSLE (ortalama ± std) |
|---|---|
| LightGBM | 0,11603 ± 0,00536 |
| Ridge | 0,11502 ± 0,00690 |

Kaggle genel (public) liderlik tablosu: proje raporu, birleştirilmiş gönderim için **0,12026** skorunu belirtiyor (o zaman yaklaşık 290. sıra). Gönderim bir takım arkadaşının Kaggle hesabından yapıldı; liderlik tablosundaki sıralar zamanla değişir.

![LightGBM özellik önemleri](images/feature_importance.png)

Grafik, ölçeklenmiş veride LightGBM'in bölünme sayısına dayalı özellik önemini gösteriyor (ilk 30 özellik).

### Notlar ve sınırlılıklar

- Çapraz doğrulamada Ridge, LightGBM'den biraz daha iyi çıktı. Birleştirme ağırlıkları (50 / 50) ayarlanmadı.
- Hiperparametreler elle belirlendi. Notebook `GridSearchCV` ve `LassoCV`'yi içe aktarıyor ama kullanmıyor, yani sistematik bir hiperparametre araması yapılmadı.
- CV fonksiyonu `cross_val_score`'a `KFold(...).get_n_splits(...)` sonucunu, yani sadece 5 sayısını veriyor. scikit-learn bu yüzden karıştırmadan 5 ardışık katman kullandı; `shuffle=True, random_state=42` ayarının etkisi yok.
- Çarpıklık, eğitim + test özellikleri birleştirilerek hesaplandı. Genel liderlik tablosu test verisinin yalnızca bir kısmını kapsadığı için bu skor bir tahmindir.
- Bölünme sayısı önemi sürekli özellikleri kayırır. `OverallQual` one-hot kodlandığı için tek bir çubuk olarak görünmez.

## Veri

Yarışma verisi (`train.csv`, `test.csv`, `sample_submission.csv`) **dahil değil**. Yarışma sayfasından indirin (Kaggle hesabı gerekir). Notebook dosyaları `/content/sample_data/` (Google Colab) altından okuyor. Başka bir yerde çalıştırmak için notebook'un başındaki bu üç yolu değiştirin.

Kaydedilmiş notebook çıktılarından uzun LightGBM uyarı kayıtları çıkarıldı. Kodun kendisi değişmedi.

## Kurulum

```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

## Yapay zeka kullanımı

Bu dokümantasyonun yazımında yapay zeka asistanlarından yararlanılmıştır.

## Yazarlar

Üç kişilik grup projesi. Depo sahibi: Şeydanur Kurbetoğlu, Bilgisayar Mühendisliği mezunu, Bitlis Eren Üniversitesi.
