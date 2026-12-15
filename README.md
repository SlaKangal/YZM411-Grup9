# Etiketsiz Öğrenilen Temsiller: Benzer Görüntü Arama ve k-NN

**YZM 411 Bilgisayarlı Görü · 2026–2027 Güz · Grup 9 · Öğr. Gör. Melisa Gözet**
Ahmet Berkay Kantarcı (D1) · Zeynep Sare Evcil (D2) · Fatma Zehra Avcu (D3) · Burak İlyas Şahin (D4) · Sıla Kangal (D5)

Üç hazır, donmuş gövdenin (ResNet-18, DINOv2-S/14, CLIP ViT-B/16) gömme vektörleri Caltech-101 üzerinde karşılaştırıldı. Karşılaştırma iki işte yapıldı: kosinüs benzerliğiyle görüntü arama (P@10, Top-1) ve az örnekle sınıflandırma (k-NN, lojistik regresyon). Model eğitilmedi, yalnızca k-NN ve lojistik regresyon eğitildi. Beş üye, birer ayarı tek değişken olarak değiştirdi (D1–D5).

## Depo düzeni (yönerge kuralı 7)
| Gereken | Yer |
|---|---|
| Slaytlar (en fazla 12) | `slaytlar/YZM411_Grup9_Sunum.pptx` (12 slayt); yedek ekler `slaytlar/YZM411_Grup9_Ekler.pptx` |
| Tahminler (sonuçlardan ayrı commit) | `tahminler/` (D1, D2, D3, D4, D5, hata kontrolü) |
| Çalışan defterler (çıktılı) | `notebooks/` (01–04, 07–10, D2); D3: `D3/notebooks/` |
| Sonuçlar | `results/` (ortak, D1, D2, D4, D5, hata kontrolü); D3: `D3/results/` |
| Sonuç tablosu | `results/sonuc_tablosu.md` ve `.csv` (Adım · Yöntem ve ayar · Ölçüt · Tahmin · Geliştirme · Kontrol · Not) |
| Grafikler | `figures/`; D3: `D3/figures/` |
| Veri ve lisans notu | `notlar/veri_ve_lisans.md` |
| Hazır model kontrolü (slayt 69) | `notlar/hazir_model_kontrolu.md`; 10 numaralı defterin sonunda da var |
| Hata incelemesi ve sonraki kontrol | `notebooks/10_hata_sonraki_kontrol.ipynb`, `results/hata_sonraki_kontrol.csv`, `figures/fig16_hata_ornekleri.png`; D2 ve D3'ün kendi hata örnekleri: `results/d2_hata_ornekleri.csv`, `D3/results/d3_hata_ornekleri.csv` |
| Bireysel notlar | `notlar/` ve `notlar/bireysel/`; D3: `D3/notlar/` |
| Yapay zekâ beyanı | `notlar/yapay_zeka_beyani.md` |

## Kurallara uyum özeti
- **Geliştirme ve kontrol ayrımı:** Bölme ≥ 45 görüntülü 77 sınıftan, sınıf başına 25 eğitim, 5 doğrulama ve 15 kontrol olarak yapıldı (seed = 42, manifest hash `fe1425d64a24`). k ve C yalnızca doğrulamada seçilip donduruldu: k = 3 / 3 / 11, C = 100 / 10 / 100. Sonuçlar yalnızca 1.155 kontrol sorgusunda raporlandı.
- **Aynı koşul:** Bütün deneyler aynı bölmeyi ve aynı cache'lenmiş gömmeleri kullanır. Her deney ortak sonucu birebir tekrar üretmeden çalışmaz (assertion).
- **İstatistik:** %95 bootstrap güven aralığı; eşleştirilmiş farklarda accuracy için kesin McNemar, P@10 için Wilcoxon.
- **Veri:** Görüntüler depoda yok. Yalnızca indirme adımı (01 defteri) ve görüntü kimlik listesi (`results/split_manifest.csv`) var.

## Çalıştırma sırası (Google Colab)
1. `notebooks/01_veri_ve_embedding` (T4 GPU): veriyi indirir, bölmeyi kurar, gömmeleri Drive'daki `cache/` klasörüne yazar.
2. `notebooks/02_ortak_analiz`: H1 arama, k ve C seçimi (yalnızca doğrulama), H2 sınıflandırma.
3. `notebooks/08_veri_ve_hata_analizi`, `notebooks/09_tsne`
4. Deneyler: `04_D1_komsu_sayisi`, `D2_normalizasyon`, `D3/notebooks/06_D3_bellek_boyutu`, `07_D4_cozunurluk` (T4 GPU), `03_D5_cls_vs_mean`
5. `notebooks/10_hata_sonraki_kontrol` (CPU)

Bütün deneyler aynı bölmeyi (`results/split_manifest.csv`, hash `fe1425d64a24`) ve aynı gömmeleri kullanır. `src/` ve `experiments/` klasörlerindeki modüller defterlerin Drive'a yazdığı kodun kopyasıdır. Gerekli paketler `requirements.txt` dosyasında.

## Deney kayıtları
Kayıt biçimi: girdi + model ve ağırlık sürümü + parametre + çıktı + yorum. Donanım: Google Colab; 01–09 Tesla T4 GPU, D2 ve D3 yalnızca CPU (önbellekteki gömmeler üzerinde çalışır). 01–09 için süreler, Colab'ın her hücre için kaydettiği çalışma süresinin toplamıdır (son çalıştırma). Bu çalıştırmada gömmeler Drive'daki önbellekten okundu; ilk çıkarım süresi buna dahil değildir.

| Defter | Toplam süre | En uzun adım |
|---|---|---|
| 01 Veri ve gömme | 40 s | Drive bağlama ve kurulum (32 s) |
| 02 Ortak analiz (H1, H2) | 1 dk 54 s | k ve C seçimi, yalnızca doğrulama (41 s) |
| 03 D5 · CLS / ortalama | 1 dk 4 s | D5 ölçüm hücresi (41 s) |
| 04 D1 · Komşu sayısı | 1 dk 5 s | D1 ölçümü ve testler (24 s) |
| 07 D4 · Çözünürlük | 7 dk 58 s | 448 px gömme çıkarımı (4 dk 5 s) ve hız ölçümü (2 dk 44 s) |
| 08 Veri ve hata analizi | 1 dk 16 s | Hata analizi (27 s), örnek görseller (25 s) |
| 09 t-SNE | 1 dk 2 s | Drive bağlama (23 s), t-SNE (17 s) |
| D2 · Normalizasyon (`notebooks/D2_normalizasyon.ipynb`) | Deney 3,1 s | CPU (x86_64), GPU kullanılmadı; süre defter çıktısında |
| D3 · Bellek boyutu (`D3/notebooks/06_D3_bellek_boyutu.ipynb`) | Deney 10,6 s · defter toplamı 1 dk 33 s | CPU (Intel Xeon 2,20 GHz, 2 çekirdek), GPU yok; `D3/results/d3_kayit.json` |


| Deney | Girdi | Model / ağırlık | Parametre | Çıktı (kontrol) | Yorum |
|---|---|---|---|---|---|
| H1 arama | 1.155 sorgu, bellek 30/sınıf | ResNet-18 IMAGENET1K_V1 · DINOv2 `facebook/dinov2-small` · CLIP `openai/clip-vit-base-patch16` | L2 + kosinüs, top-10 | P@10 0,792 / 0,934 / 0,879 | DINOv2 en yüksek; güven aralıkları örtüşmüyor |
| H2 | Aynı | Aynı | k = 3 / 3 / 11, C = 100 / 10 / 100 | k-NN 0,881 / 0,958 / 0,942; LogReg 0,917 / 0,977 / 0,965 | LogReg her modelde daha iyi, fark zayıf temsilde en büyük |
| D1 | Aynı | Aynı | k = 1 / 5 / 20 | `results/d1_k.csv` | 1 → 5 artışı ResNet ve CLIP'te anlamlı |
| D2 | Aynı | Aynı | ham / L2 / merkezleme + L2 | Aynı | L2, ResNet'te +27,4 puan |
| D3 | Aynı | Aynı | m = 5 / 15 / 30 | Aynı | Azalan getiri |
| D4 | Aynı | Aynı | 224 / 448 px | Aynı | Yalnızca DINOv2'de küçük kazanç, 5,5× süre |
| D5 | Aynı | DINOv2 | CLS / yama ortalaması | Aynı | CLS anlamlı ölçüde iyi |
| Hata kontrolü | Kayıtlı arama sonuçları | Üç model | Birleşik etiketlerle yeniden puanlama | `hata_sonraki_kontrol.csv` | Tanı kontrolü, ana sonucun yerine geçmez |

## Sürümler
Python 3.13.18 · torch 2.14.1+cu130 · torchvision 0.29.1 · transformers 5.24.1 · scikit-learn 1.6.1 · numpy 2.4.6 · pandas 2.2.3

## Kaynakça
- Fei-Fei, L., Fergus, R., Perona, P. (2004). Learning generative visual models from few training examples. CVPR Workshop on Generative-Model Based Vision.
- He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
- Dosovitskiy, A. et al. (2021). An Image is Worth 16x16 Words. ICLR.
- Caron, M. et al. (2021). Emerging Properties in Self-Supervised Vision Transformers. ICCV.
- Oquab, M. et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. TMLR.
- Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. ICML.
- Darcet, T. et al. (2024). Vision Transformers Need Registers. ICLR.
- van der Maaten, L., Hinton, G. (2008). Visualizing Data using t-SNE. JMLR.
- McNemar, Q. (1947). Psychometrika. · Wilcoxon, F. (1945). Biometrics Bulletin.
- Gözet, M. YZM 411 Bilgisayarlı Görü ders slaytları (51–58, 62–63, 69).

## Tahminler hakkında not
Bütün deney tahminleri, deney çalıştırılmadan önce ilgili defterin ilk markdown hücresine yazıldı. D2 tahmini GitHub'a sonuçlardan önce ayrı commit olarak yüklendi. D1, D3, D4 ve D5 için ayrı commit adımı zamanında yapılmadı. Bu deneylerin tahmin dosyaları, defterdeki metnin aynısıyla, sonuçlardan ayrı bir commit olarak sonradan yüklendi; commit saatleri GitHub'da görünür.

Tahminin sonuçtan önce var olduğu Google Drive sürüm geçmişinden doğrulanabilir (Colab: Dosya → Düzeltme geçmişi; saatler UTC+3):

| Deney | Tahminli defterin Drive'daki ilk sürümü | İlk sonuç dosyasının oluşma saati |
|---|---|---|
| D5 | 12.12.2026 15:00 (`03_D5_cls_vs_mean.ipynb`) | 12.12.2026 15:01 (`d5_pooling.csv`) |
| D1 | 14.12.2026 00:46 (`04_D1_komsu_sayisi.ipynb`) | 14.12.2026 00:58 (`d1_k.csv`) |
| D4 | 14.12.2026 17:17 (`07_D4_cozunurluk.ipynb`) | 14.12.2026 17:23 (`d4_retrieval.csv`) |
| D2 | GitHub commit `118eccd` (14.12 12:14) | GitHub commit `2b629bb` (14.12 14:24) |

Hata kontrolünün tahmini (`tahminler/hata_kontrolu_tahmin.md`) kontrolden önce yazıldı. Ortak adımlar (H1, H2) için çalıştırmadan önce yazılmış ayrı bir tahmin kaydı yoktur.
