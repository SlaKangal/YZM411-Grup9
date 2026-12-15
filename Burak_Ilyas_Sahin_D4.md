# Bireysel not — Burak İlyas Şahin (D4 · Görüntü çözünürlüğü)

**Deney ve dosyalar:** D4 · Girdi çözünürlüğünün (224 → 448 px) arama başarısına ve maliyetine etkisi. Defter `notebooks/07_D4_cozunurluk.ipynb`; sonuçlar `results/d4_retrieval.csv`, `results/d4_tests.csv`, `results/d4_timing.csv`; grafik `figures/fig14_d4_resolution.png`. İlk çalıştırmayı kendi bölmemde yaptım. Tutarlılık için deney, grubun ortak bölmesinde (manifest `fe1425d64a24`) Sıla Kangal tarafından üç modelle tekrar çalıştırıldı (Colab, Tesla T4, toplam 7 dk 58 s). Slayttaki sayılar ortak bölmeden. Benim katkım: D4 deneyinin sorumluluğu, kendi bölmemdeki ilk çalıştırma, sonuçların yorumlanması ve sunumda 5. ve 12. slaytların anlatımı. Her adımda Claude Sonnet 5.5'ten yararlandım (bkz. `notlar/yapay_zeka_beyani.md`).

**Önceki tahmin:** 448 pikselde ayrıntılar daha fazla yamaya dağılır, bu yüzden başarı artabilir. Ancak modeller 224 pikselde eğitildiği için değişmeyebilir, hatta düşebilir. DINOv2'nin en dayanıklı olmasını, sürenin ViT'lerde 4–16 kat, ResNet'te yaklaşık 4 kat artmasını bekledik.

**Ölçülen sonuç (1.155 kontrol sorgusu, Precision@10, 224 → 448 px):**
- DINOv2-S/14: 0,934 → 0,941 (+0,6 puan, Wilcoxon p = 0,005); süre 4,8 → 26,2 ms/görüntü (5,5×)
- CLIP ViT-B/16: 0,879 → 0,808 (−7,0 puan, p < 0,001); süre 11,4 → 54,8 ms (4,8×)
- ResNet-18: 0,792 → 0,658 (−13,4 puan, p < 0,001); süre 0,9 → 3,3 ms (3,5×)

DINOv2'nin Top-1 artışı (+0,5) anlamlı değil (McNemar p = 0,31). Kendi bölmemdeki ilk çalıştırma da aynı yönü verdi (+0,4 / −7,1 / −12,8).

**Açıklama:** Tahmin tuttu. Yalnızca DINOv2 448 pikselde küçük ama anlamlı bir kazanç sağladı. Bunun olası nedeni, DINOv2'nin eğitiminde farklı çözünürlüklerin de kullanılmış olması. CLIP ve ResNet-18 ise eğitim çözünürlüğünün dışına çıkınca belirgin geriledi. Maliyet açısından DINOv2'nin 0,6 puanlık kazancı 5,5 kat süreye mal oluyor; pratikte 224 piksel daha mantıklı.

**Sonraki kontrol:** 336 piksel gibi bir ara çözünürlük. Beklenti: DINOv2'de kazancın büyük kısmını daha düşük maliyetle vermesi. Bu kontrol çalıştırılmadı.
