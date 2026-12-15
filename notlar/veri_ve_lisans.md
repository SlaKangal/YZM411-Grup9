# Veri ve lisans notu

## Veri seti
- **Caltech-101**: Fei-Fei, Fergus ve Perona (2004). Lisans: CC BY 4.0 (CaltechDATA kaydı). İndirme `torchvision.datasets.Caltech101(root, download=True)` ile yapılır, torchvision 0.29.1. `BACKGROUND_Google` torchvision tarafından çıkarılır.
- Bu depoda **görüntü yoktur.** Yalnızca indirme adımı (01 defteri, Hücre 4) ve kullanılan görüntü kimlik listesi (`results/split_manifest.csv`: `ds_idx`, sınıf, bölüm, dosya yolu) yer alır.
- Slaytlardaki ve `figures/` içindeki küçük örnek görseller Caltech-101'den alınmıştır. Atıf yukarıdadır.
- Bölme: ≥ 45 görüntülü 77 sınıf, sınıf başına 25 eğitim / 5 doğrulama / 15 kontrol, seed = 42, manifest hash `fe1425d64a24`.

## Modeller
| Model | Kaynak ve sürüm | Lisans |
|---|---|---|
| ResNet-18 | torchvision 0.29.1, `ResNet18_Weights.IMAGENET1K_V1` | BSD-3-Clause (torchvision) |
| DINOv2-S/14 | Hugging Face `facebook/dinov2-small`, commit `ed25f3a31f01632728cabb09d1542f84ab7b0056` | Apache-2.0 |
| CLIP ViT-B/16 | Hugging Face `openai/clip-vit-base-patch16`, commit `57c216476eefef5ab752ec549e440a49ae4ae5f3` | MIT |

Lisans bağlantıları `results/model_info.csv` dosyasında. Teslimden önce her bağlantıyı bir kez açıp lisansı kontrol edin.

## Yazılım
Python 3.13.18 · torch 2.14.1+cu130 · torchvision 0.29.1 · transformers 5.24.1 · scikit-learn 1.6.1 · numpy 2.4.6 · pandas 2.2.3 · Google Colab, Tesla T4.

## Bildirilen sayılar
Bütün sayılar bizim ölçümümüzdür. Makalelerde ya da model sayfalarında bildirilen hiçbir sayı sonuç olarak kullanılmadı.
