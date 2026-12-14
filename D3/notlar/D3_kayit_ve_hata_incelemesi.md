# D3 · Kayıt, kaynak, hazır model kontrolü ve hata incelemesi

## 1. Kayıt (girdi + model ve ağırlık sürümü + parametre + çıktı + yorum + donanım ve süre)

| Alan | Değer |
|---|---|
| **Girdi** | Caltech-101, BACKGROUND_Google çıkarıldı, 77 sınıf, 3.465 görüntü; sınıf başına 25 eğitim + 5 doğrulama (30 bellek) + 15 sorgu; ortak bölme `split_manifest.csv` (seed 42). Gömmeler ortak önbellekten (`cache/*_r224_*.npz`) okundu; D3'te model çalıştırılmadı. |
| **Model ve ağırlık sürümü** | ResNet-18: torchvision `IMAGENET1K_V1` (avgpool, 512) · DINOv2-S/14: `facebook/dinov2-small` (CLS, 384) · CLIP ViT-B/16: `openai/clip-vit-base-patch16` (görsel kodlayıcı + projeksiyon, 512). Tam commit karmaları ortak 00 defterinin `surum_lisans.csv` dosyasında. |
| **Parametre** | Tek değişken: bellek m ∈ {5, 15, 30} sınıf başına. Sabit: L2 + kosinüs, çoğunluk oyu (eşitlikte benzerlik toplamı), k = 3 / 3 / 11 (ortak doğrulamada seçildi). Bootstrap: 5.000 örnekleme, seed 42. |
| **Çıktı** | `results/d3_memory.csv`, `d3_memory_karsilastirma.csv`, `d3_memory_tekrarlar.csv`, `d3_hata_ornekleri.csv`, `d3_sonuc_tablosu.csv`; `figures/fig13*.png` |
| **Yorum** | `notlar/D3_bireysel_not.md` |
| **Donanım** | Google Colab, CPU (Intel Xeon @ 2,20 GHz, 2 çekirdek), GPU yok (`results/d3_kayit.json`) |
| **Süre** | Ana deney (3 gövde × 3 bellek × 2 k) 10,6 sn; tüm defter (Caltech-101 indirme ve hata incelemesi dahil) 92,9 sn |
| **Yazılım** | Python 3.13.18, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3 |

## 2. Hazır model kontrolü (5 soru)
1. **Ön işleme seçilen ağırlıkla uyumlu mu?** Evet. Her ağırlık kendi ön işlemesiyle gömüldü: ResNet-18 bilinear, kısa kenar 256, merkez 224, ImageNet ortalama/std; DINOv2 bicubic, 256, merkez 224, ImageNet ortalama/std; CLIP bicubic, kısa kenar 224, merkez 224, CLIP ortalama/std (ortak 00 defterindeki gömme kodu).
2. **Çıktıdaki sınıf kimliği hangi etikete ait?** Modellerin kendi sınıf çıktıları kullanılmıyor (ResNet-18'de `fc` kaldırıldı; CLIP'te yalnızca görsel kodlayıcı). Tahmin edilen kimlik, Caltech-101 klasör adlarının sıralanmasıyla oluşan 77 sınıfın kimliğidir.
3. **`eval` ve `inference_mode` doğru yerde mi?** Ortak gömme kodunda model `.eval()` ile yüklendi ve gömme `torch.inference_mode()` altında hesaplandı. D3'te yeniden hesaplama yok.
4. **Kutu hangi görüntü ölçeğine ait?** Kutu yok (sınıflandırma). Görüntü ölçeği 224 piksel.
5. **Maske sürekli skor mu, sınıf kimliği mi taşıyor?** Maske yok (segmentasyon yok).

## 3. Kaynak ve lisans
| Kaynak | Sürüm | Lisans |
|---|---|---|
| Caltech-101 (https://data.caltech.edu/records/mzrjq-6wc02) | 101_ObjectCategories, BACKGROUND_Google çıkarıldı | CC BY 4.0 |
| ResNet-18 | torchvision `IMAGENET1K_V1` | BSD-3-Clause (kod); ağırlıklar ImageNet ile eğitilmiştir |
| DINOv2-S/14 | `facebook/dinov2-small` | Apache-2.0 |
| CLIP ViT-B/16 | `openai/clip-vit-base-patch16` | MIT |

Veri görüntüleri bu depoya yüklenmedi. Yalnızca indirme adresi ve görüntü kimlik listesi (ortak `split_manifest.csv`; hata örneklerinin dosya adları `results/d3_hata_ornekleri.csv`) paylaşıldı.

## 4. Hata incelemesi (CLIP ViT-B/16, k = 11, kontrol kümesi)
m = 5'te 185, m = 30'da 67 hata var. 185 hatanın 133'ü m = 30'da düzeliyor (**düzelen**), 52'si düzelmiyor (**kalıcı**); m = 5'te doğru olan 15 sorgu m = 30'da yanlış oluyor (**bozulan**). Her gruptan 2 örnek seed 42 ile rastgele seçildi (sonuca bakılarak seçilmedi); oy dağılımları k = 11 komşunun sınıflarıdır.

| # | Grup | Dosya | Gerçek → m=5 / m=30 | Oylar (m=5 → m=30) |
|---|---|---|---|---|
| 1 | düzelen | `accordion/image_0010.jpg` | accordion → grand_piano / accordion | grand_piano:5, accordion:4 → accordion:8, grand_piano:3 |
| 2 | düzelen | `lamp/image_0038.jpg` | lamp → windsor_chair / lamp | windsor_chair:4, lamp:2, chandelier:2 → lamp:7, chandelier:4 |
| 3 | kalıcı | `cougar_face/image_0050.jpg` | cougar_face → kangaroo / cougar_body | kangaroo:5, cougar_body:4 → cougar_body:7, kangaroo:3, cougar_face:1 |
| 4 | kalıcı | `yin_yang/image_0023.jpg` | yin_yang → watch / watch | watch:4, cellphone:2, cup:1 → watch:11 |

**Örnek 1 (accordion).** Görüntüde tuşlu bir akordeon 45° döndürülmüş ve siyah köşelerle çevrelenmiş; klavye kısmı piyanoya benziyor. m = 5'te doğru sınıf (accordion) en fazla 5 oy alabilirken 5 oy alan grand_piano öne geçti; m = 30'da doğru sınıfın örnekleri çoğaldı (8 oy). Olası neden: görsel benzerlik (tuşlar) ve k = 11 > m = 5 olduğu için oy dengesinin bozulması. Düzeltme: daha büyük bellek ya da k'yı bellek boyutuna göre küçültmek; nitekim bu sorguda k = 1 ile m = 5'te doğru tahmin çıkıyor.

**Örnek 2 (lamp).** Gövdesi kuru dal gibi görünen bir masa lambası; m = 5'te oylar dağınık (windsor_chair:4, lamp:2, chandelier:2): bellekteki 5 lamba örneği bu alışılmadık gövdeyi karşılayamıyor. Olası neden: az örnekle sınıf içi çeşitliliğin temsil edilememesi (ahşap gövde sandalyeye benziyor). Düzeltme: daha büyük bellek (m = 30'da lamp:7) ya da k = 1 (en yakın komşu lamba; k = 1 ile doğru).

**Örnek 3 (cougar_face).** Etiket "cougar_face" iken görüntü karda yürüyen bir pumanın yandan gövde görünümü; m = 30'da seçilen sınıf cougar_body. Olası neden: Caltech-101'de cougar_face ve cougar_body sınıfları görsel olarak çok yakın; bu hata modelden çok sınıf tanımından kaynaklanıyor. Daha büyük bellek bunu düzeltmedi; k = 1 ile m = 5'te de yanlış. Azaltabilecek yöntem: yüz bölgesine odaklanan bir kırpma ya da iki sınıfı birleştirmek; bu D3'ün kapsamı dışında.

**Örnek 4 (yin_yang).** Görüntüde kadranı yin-yang deseniyle yapılmış bir saat var; m = 30'da 11 komşunun hepsi `watch`. Olası neden: görüntüde nesne gerçekten bir saat; etiket belirsizliği (CLIP'in anlamsal temsili "saat"i yakalamış). Bellek artışı ya da k bunu düzeltmez; azaltabilecek şey etiketin gözden geçirilmesi.

*Bozulan örnekler (kısa):* `dolphin/image_0008.jpg` bir masaüstü duvar kağıdı (Windows simgeleri) ve m = 30'da `laptop` oyu 8'e çıktı; `Faces/image_0034.jpg` m = 30'da Faces_easy'e gitti (oylar 6'ya 5; iki sınıf da yüz fotoğrafları içeriyor). Bellek büyüdükçe benzer sınıfların örnekleri de çoğalıyor.

**Sonraki kontrol.** m = 5 ve k = 1 ile CLIP kontrol accuracy'si %86,58 (baseline k = 11: %83,98; +2,60 puan). m = 5'te hatası düzelen 133 sorgunun %55'i k = 1 ile de doğru bilinmiştir; yani m = 5'teki hataların önemli bir kısmı k > m etkisiyle açıklanıyor, kalan kısım gerçekten az örnekten geliyor. Bu satır sonuç tablosunda ayrı satırdır (ek analiz; k kontrol hatalarına bakılarak seçildi, ana sonuç değildir).

## 5. Sonuç tablosu (yönerge biçimi)
| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |
|---|---|---|---|---|---|---|
| D3 | ResNet-18 + k-NN (k=3); bellek 5/sınıf | Accuracy / macro-F1 | başlangıç noktası | k=3 doğrulamada seçildi | 0,82 / 0,81 | |
| D3 | ResNet-18 + k-NN (k=3); bellek 15/sınıf | Accuracy / macro-F1 | m=5'ten yüksek | k=3 doğrulamada seçildi | 0,87 / 0,86 | |
| D3 | ResNet-18 + k-NN (k=3); bellek 30/sınıf | Accuracy / macro-F1 | m=15'ten yüksek; kazanç 5→15'ten küçük | k=3 doğrulamada seçildi | 0,88 / 0,88 | |
| D3 | DINOv2-S/14 + k-NN (k=3); bellek 5/sınıf | Accuracy / macro-F1 | başlangıç noktası | k=3 doğrulamada seçildi | 0,94 / 0,94 | |
| D3 | DINOv2-S/14 + k-NN (k=3); bellek 15/sınıf | Accuracy / macro-F1 | m=5'ten yüksek | k=3 doğrulamada seçildi | 0,96 / 0,96 | |
| D3 | DINOv2-S/14 + k-NN (k=3); bellek 30/sınıf | Accuracy / macro-F1 | m=15'ten yüksek; kazanç 5→15'ten küçük | k=3 doğrulamada seçildi | 0,96 / 0,96 | |
| D3 | CLIP ViT-B/16 + k-NN (k=11); bellek 5/sınıf | Accuracy / macro-F1 | başlangıç noktası | k=11 doğrulamada seçildi | 0,84 / 0,83 | k > m |
| D3 | CLIP ViT-B/16 + k-NN (k=11); bellek 15/sınıf | Accuracy / macro-F1 | m=5'ten yüksek | k=11 doğrulamada seçildi | 0,91 / 0,91 | |
| D3 | CLIP ViT-B/16 + k-NN (k=11); bellek 30/sınıf | Accuracy / macro-F1 | m=15'ten yüksek; kazanç 5→15'ten küçük | k=11 doğrulamada seçildi | 0,94 / 0,94 | |
| D3-hata incelemesi sonrası | CLIP ViT-B/16 + k-NN (k=1); bellek 5/sınıf | Accuracy / macro-F1 | k > m hatayı artırıyor; k=1 azaltır | yok | 0,87 / 0,86 | ek analiz; ana sonuç değil |

## 6. Sınırlılıklar
- k, ortak baseline'da 30'luk bellekle seçildi ve tek değişken kuralı gereği sabit tutuldu; küçük belleklerde en iyi k farklı olabilir.
- Ana sonuç tek bir bellek sıralamasına dayanır; alt küme varyansı yalnızca ek analizde (5 tekrar, `d3_memory_tekrarlar.csv`) ölçüldü. CLIP m = 5 ana değeri (%83,98), tekrar ortalamasının (%85,66 ± 1,27) yaklaşık 1,3 std altında. m = 30'da std = 0 kararlılık değil, seçimin olmamasıdır.
- 9 McNemar testi için çoklu karşılaştırma düzeltmesi yapılmadı.
- Hata incelemesi, 6 örneğe dayanır; sınıf bazında genelleme yapmaz.
- Yalnızca Caltech-101 (77 sınıf) ve üç gövde.
