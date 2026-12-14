# D3 · Bellek boyutunun etkisi — bireysel not

**Sorumlu:** Fatma Zehra Avcu · **Ders:** YZM 411 Bilgisayarlı Görü · **Grup:** 9

## Soru ve kurulum
Sınıf başına bellekte tutulan görüntü sayısı (m = 5, 15, 30) k-NN doğruluğunu nasıl etkiler? Tek değişken m'dir. Ortak ayarlar sabit tutuldu: Caltech-101 (BACKGROUND_Google çıkarıldı, 77 sınıf), ortak bölme (sınıf başına 30 bellek, 15 sorgu; toplam 1.155 sorgu), 224 px gömmeler, L2 + kosinüs, çoğunluk oyu, k = ortak baseline'da doğrulamayla seçilen değer. Alt kümeler iç içedir (5 ⊂ 15 ⊂ 30; `rank_in_class < m`). m = 30 sonucu ortak k-NN sonuçlarıyla birebir aynı çıktı (defterdeki assertion ile doğrulandı).

## Sonuçlar
k-NN accuracy (%), [%95 bootstrap GA]:

| Gövde | m = 5 | m = 15 | m = 30 |
|---|---|---|---|
| ResNet-18 (k=3) | 81.82 [79.57–84.07] | 86.67 [84.68–88.57] | 88.14 [86.32–89.96] |
| DINOv2-S/14 (k=3) | 93.68 [92.21–95.06] | 96.02 [94.89–97.06] | 95.84 [94.63–96.97] |
| CLIP ViT-B/16 (k=11) | 83.98 [81.73–86.06] | 91.17 [89.52–92.73] | 94.20 [92.81–95.50] |

Eşleştirilmiş farklar (aynı 1.155 sorgu, puan; kesin McNemar):

| Gövde | 5 → 15 | 15 → 30 | 5 → 30 |
|---|---|---|---|
| ResNet-18 | +4,85 (p < 0,001) | +1,47 (p = 0,064) | +6,32 (p < 0,001) |
| DINOv2-S/14 | +2,34 (p < 0,001) | −0,17 (p = 0,82) | +2,16 (p = 0,001) |
| CLIP ViT-B/16 | +7,19 (p < 0,001) | +3,03 (p < 0,001) | +10,22 (p < 0,001) |

![D3 öğrenme eğrisi](../figures/fig13_d3_learning_curve.png)

![D3 bellek artışının getirisi (eşleştirilmiş fark)](../figures/fig13b_d3_paired_diff.png)

## Bulgular
1. **Azalan getiri hipotezi üç gövdede de doğrulandı:** 5→15 kazancı, 15→30 kazancından büyük (ResNet-18 +4,85 / +1,47; DINOv2 +2,34 / −0,17; CLIP +7,19 / +3,03).
2. **DINOv2 erken doygunluğa ulaşıyor.** 15→30 farkı −0,17 puan, GA sıfırı içeriyor (−0,95 … +0,61; p = 0,82). Sınıf başına 15 görüntü, bu veri kümesinde yeterli görünüyor.
3. **CLIP bellekten en çok kazanan gövde** (5→30: +10,22 puan; ResNet-18 +6,32; DINOv2 +2,16). Az örnekte zayıf (m = 5'te %83,98), m = 30'da %94,20'ye çıkıyor ve 15→30 kazancı hâlâ anlamlı.
4. **Örnek verimliliği:** DINOv2 sınıf başına yalnızca 5 görüntüyle %93,68 alıyor. Bu, ResNet-18'in 30 görüntüyle aldığı %88,14'ün 5,5 puan üzerinde; CLIP'in 30 görüntüyle aldığı %94,20'nin ise 0,5 puan altında (GA'lar örtüşüyor; bu ikisi için eşleştirilmiş test yapılmadı).
5. **k > m etkisi (CLIP).** m = 5'te k = 11 olduğundan komşuların en az 6'sı başka sınıftan gelmek zorunda. Ek analizde k = 1 ile CLIP m = 5'te %86,58 (ana: %83,98; +2,60 puan). m = 30'da ise k = 11 daha iyi (%94,20 / k = 1: %92,47). Gövde sıralaması bundan etkilenmiyor: k = 1 ile bile CLIP, m = 5'te DINOv2'nin (%93,68) belirgin altında. (Bkz. fig13c.)
6. **Alt küme seçimine duyarlılık (ek analiz, 5 tekrar).** Standart sapma en fazla 1,27 puan (CLIP, m = 5: ortalama %85,66). Ana deneydeki CLIP m = 5 değeri (%83,98) bu ortalamanın yaklaşık 1,3 std altında; yani CLIP'in düşük bellekteki performansı ana sonuçta biraz kötümser olabilir. Gövde sıralaması tekrarlarda da aynı (m = 5: DINOv2 %94,16 > CLIP %85,66 > ResNet-18 %81,13).

![baseline k ve k = 1](../figures/fig13c_d3_k1_vs_baseline.png)

## Sınırlılıklar
- k, ortak baseline'da 30'luk bellekle seçildi ve tek değişken kuralı gereği sabit tutuldu; küçük belleklerde en iyi k farklı olabilir.
- Ana sonuç tek bir bellek sıralamasına dayanır; alt küme varyansı yalnızca ek analizde (5 tekrar) ölçüldü. m = 30'da tüm bellek kullanıldığı için std = 0'dır (bu kararlılık değil, seçimin olmamasıdır).
- 9 McNemar testi için çoklu karşılaştırma düzeltmesi yapılmadı.
- Yalnızca Caltech-101 (77 sınıf) ve üç gövde; sonuçlar başka veri kümelerine doğrudan genellenmez.

## Dosyalar
- `notebooks/06_D3_bellek_boyutu.ipynb` — çalıştırılmış defter
- `results/d3_memory.csv` — ana sonuç + k = 1 ek analizi + macro-F1 + GA
- `results/d3_memory_karsilastirma.csv` — eşleştirilmiş farklar, GA, McNemar
- `results/d3_memory_tekrarlar.csv` — 5 farklı alt küme sıralaması
- `figures/fig13_d3_learning_curve.png` — öğrenme eğrisi
- `figures/fig13b_d3_paired_diff.png` — 5→15 ve 15→30 kazançları, eşleştirilmiş fark ve %95 GA
- `figures/fig13c_d3_k1_vs_baseline.png` — baseline k ve k = 1 karşılaştırması (k > m etkisi)
