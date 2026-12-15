# Hazır model kontrolü (ders slaytı 69)

Bu bölüm 10 numaralı defterin sonunda da yer alır. Çalışmada hiçbir model sınıf, kutu ya da maske üretmek için kullanılmadı. Üç model yalnızca **donmuş özellik çıkarıcı** olarak kullanıldı ve çıktıları embedding vektörleri.

| # | Soru | ResNet-18 | DINOv2-S/14 | CLIP ViT-B/16 |
|---|---|---|---|---|
| 1 | Ön işleme, seçilen ağırlıkla uyumlu mu? | Evet. `ResNet18_Weights.IMAGENET1K_V1.transforms()` ile 256'ya yeniden boyutlandırma, 224 merkez kırpma ve ImageNet ortalama/std. | Evet. `facebook/dinov2-small` işlemcisi ile 256 bicubic, 224 kırpma ve ImageNet ortalama/std. Belirteç sayısı (1 + 256) assertion ile doğrulandı. | Evet. `openai/clip-vit-base-patch16` işlemcisi ile 224 bicubic ve CLIP'e özgü ortalama/std (ImageNet'inkinden farklı). |
| 2 | Çıktıdaki sınıf kimliği hangi etikete ait? | **Uygulanmaz.** Sınıflandırma başlığı kullanılmadı, avgpool sonrası 512 boyutlu vektör alındı. ImageNet sınıf kimliği hiç okunmadı. | **Uygulanmaz.** Modelin sınıf başlığı yok, CLS belirteci (384) kullanıldı. | **Uygulanmaz.** Metin kodlayıcı ve sıfır-atış sınıf adları kullanılmadı, görüntü projeksiyonu (512) kullanıldı. |
| | Bizim etiketlerimiz | Sınıf kimlikleri `split_manifest.csv` içindeki `label` → `class_name` eşlemesinden gelir (Caltech-101 klasör adları). k-NN ve LogReg bu etiketlerle çalışır. Her cache yüklemesinde sıra ve etiket eşleşmesi assertion ile denetlendi. | | |
| 3 | eval ve inference_mode doğru yerde mi? | Evet. Model yüklenir yüklenmez `model.eval()` çağrıldı. Bütün ileri geçişler `torch.inference_mode()` bloğu içinde yapıldı. Ağırlıklar donmuş, hiçbir model eğitilmedi. | Aynı | Aynı |
| 4 | Kutu hangi görüntü ölçeğine ait? | **Uygulanmaz.** Nesne tespiti yok, kutu üretilmiyor. | Uygulanmaz | Uygulanmaz |
| 5 | Maske sürekli skor mu, sınıf kimliği mi taşıyor? | **Uygulanmaz.** Bölütleme yok, maske üretilmiyor. | Uygulanmaz | Uygulanmaz |

**Ölçekle ilgili ek not (D4):** 448 pikselde DINOv2 ve CLIP konum gömmeleri `interpolate_pos_encoding=True` ile ara değerlendi. Yama sayıları (DINOv2 1.024, CLIP 784) assertion ile doğrulandı. Böylece girdinin gerçekten 448 piksel olduğu, ön işlemenin onu 224'e küçültmediği kontrol edildi.
