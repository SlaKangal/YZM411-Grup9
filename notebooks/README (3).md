# Etiketsiz Öğrenilen Temsiller: Benzer Görüntü Arama ve k-NN

**YZM 411 Bilgisayarlı Görü · Grup 9**

Etiket kullanmadan öğrenilmiş (ya da etiketten bağımsız kullanılan) görüntü temsillerinin, Caltech-101 üzerinde **benzer görüntü arama (retrieval)** ve **k-NN sınıflandırma** başarısını karşılaştırıyoruz.

## Ekip

| Üye | Bireysel deney |
|---|---|
| Ahmet Berkay Kantarcı | D1: Komşu sayısının (k) etkisi |
| Zeynep Sare Evcil | D2: Normalizasyonun etkisi |
| Fatma Zehra Avcu | D3: Bellek (sınıf başına örnek) boyutunun etkisi |
| Burak İlyas Şahin | D4: Giriş çözünürlüğünün etkisi (DINOv2, 224 / 448 px) |
| Sıla Kangal | D5: DINOv2 CLS ve patch mean pooling karşılaştırması |

## Kurulum ve ortak baseline

- **Veri seti:** Caltech-101; en az 45 görüntüsü olan sınıflar alınır. Her sınıf **25 train (bellek) / 5 val / 15 query** olarak bölünür. Query görüntüleri hiçbir hiperparametre seçiminde kullanılmaz.
- **Modeller:**
  - ResNet-18, avgpool çıktısı (512 boyut)
  - DINOv2-S/14, CLS token (384 boyut)
  - CLIP ViT-B/16, görüntü projeksiyonu (512 boyut)
- **Ortak ayarlar:** seed = 42 · 224 piksel · L2 normalizasyon + kosinüs benzerliği
- **Ölçütler:** Top-1 retrieval, P@10, k-NN accuracy; karşılaştırmalarda kesin McNemar testi ve %95 güven aralıkları.

## Depo yapısı

```
.
├── src/            # Ortak kod: config, data, models, extract
├── notebooks/      # 01–09 Colab defterleri (çıktılarıyla birlikte)
├── results/        # Deneylerin ürettiği .csv tabloları
├── figures/        # Sunumdaki grafikler (fig01–fig14)
├── presentation/   # Sunum dosyası
└── README.md
```

Veri seti, embedding cache'i ve model ağırlıkları `.gitignore` ile depoya alınmaz.

## Defterler ve çalıştırma sırası

| Defter | İçerik | Sorumlu |
|---|---|---|
| 01 | Veri hazırlama ve embedding çıkarımı (cache oluşturur) | Sıla |
| 02 | Ortak analiz (H1, H2) | Sıla |
| 03 | D5: CLS ve mean pooling | Sıla |
| 04_D1_komsu_sayisi | k = 1, 5, 20 için k-NN accuracy | Ahmet Berkay |
| 05_D2_normalizasyon | Ham / L2 / merkezleme + L2 için P@10 | Zeynep |
| 06_D3_bellek_boyutu | Sınıf başına 5, 15, 30 bellek görüntüsü | Zehra |
| 07_D4_cozunurluk | DINOv2 224 ve 448 px, P@10 ve süre (GPU gerekir) | Burak |
| 08_veri_ve_hata_analizi | Veri seti grafikleri ve hata analizi | Zehra |
| 09_tsne | t-SNE görselleştirmesi | Burak |

**Çalıştırma:** Defterler Google Colab için hazırlanmıştır. Önce 01 çalıştırılır (veriyi indirir ve embedding cache'ini oluşturur); diğer defterler bu cache'i kullanır. Proje klasörü Drive'da `MyDrive/YZM411_Grup9` yolunda olmalıdır. 07 için *Runtime → Change runtime type → T4 GPU* seçilmelidir.

Her deney defteri, kendi baseline koşulunun ortak sonuçları birebir tekrar ürettiğini assertion ile denetler.

## Sonuçlar

<!-- Sunum tamamlanınca ana tablolar buraya eklenecek. -->

| Model | Top-1 | P@10 | k-NN accuracy |
|---|---|---|---|
| ResNet-18 | | | |
| DINOv2-S/14 | | | |
| CLIP ViT-B/16 | | | |
