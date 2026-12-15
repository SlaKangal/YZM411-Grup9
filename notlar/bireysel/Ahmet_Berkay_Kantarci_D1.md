# Bireysel not — Ahmet Berkay Kantarcı (D1 · Komşu sayısı)

**Deney ve dosyalar:** D1 · k-NN'de komşu sayısının etkisi. Defter `notebooks/04_D1_komsu_sayisi.ipynb`; sonuçlar `results/d1_k.csv`, `results/d1_tests.csv`; grafikler `figures/fig11_d1_k.png`, `figures/fig11b_d1_val_curve.png`. Defter, tutarlılık için grubun ortak bölmesinde (manifest `fe1425d64a24`) Colab'da Tesla T4 ile çalıştırıldı (toplam 1 dk 5 s). Ortak bölmedeki çalıştırmayı Sıla Kangal yaptı. Benim katkım: D1 deneyinin sorumluluğu, sonuçların yorumlanması ve sunumda 1, 2, 8 ve 9. slaytların anlatımı. Her adımda Claude Opus 5.5'ten yararlandım (bkz. `notlar/yapay_zeka_beyani.md`).

**Önceki tahmin:** k = 1 tek komşuya dayandığı için gürültüye duyarlı olur. k = 20'de komşuların bir kısmı başka sınıflardan gelebilir, çünkü sınıf başına yalnızca 30 bellek görüntüsü var. Bu yüzden orta bir k değerinin en iyi sonucu vermesini bekledik.

**Ölçülen sonuç (1.155 kontrol sorgusu, k-NN accuracy, k = 1 / 5 / 20):**
- ResNet-18: 0,856 / 0,894 / 0,888
- DINOv2-S/14: 0,957 / 0,960 / 0,958
- CLIP ViT-B/16: 0,925 / 0,939 / 0,929

k = 1'den 5'e geçiş ResNet-18'de +3,7 puan (McNemar p < 0,001), CLIP'te +1,4 puan (p = 0,033) kazandırıyor; DINOv2'de anlamlı değil (p = 0,62). k = 5'ten 20'ye düşüş hiçbir modelde anlamlı değil.

**Açıklama:** Tahmin kısmen tuttu. k = 1 zayıf temsillerde gerçekten zayıf, çünkü oylama tek bir yanlış komşunun etkisini siliyor. Ancak büyük k'nin zararı ölçülebilir düzeyde değil. DINOv2'de k neredeyse etkisiz: komşulukları zaten temiz, ilk komşular çoğunlukla doğru sınıftan. Desen H2 ile aynı: k-NN'in zayıflığı en çok ResNet-18'de görülüyor.

**Sonraki kontrol:** Uzaklıkla ağırlıklı oylama (yakın komşuya daha çok ağırlık). Beklenti: k = 20'deki küçük düşüşü ortadan kaldırması ve k seçimini daha az önemli hâle getirmesi. Bu kontrol çalıştırılmadı.
