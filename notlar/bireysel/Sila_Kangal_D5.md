# Bireysel not — Sıla Kangal (D5 · Gömme türü)

**Çalıştırdığım deney ve dosya:** D5, `notebooks/03_D5_cls_vs_mean.ipynb`. Sonuçlar `results/d5_pooling.csv`, `d5_paired_diff.csv` ve `d5_per_class.csv` dosyalarında, grafikler `figures/fig15*`. Ortak adımları (01, 02, 08, 09) ve tutarlılık için D1–D4'ü de ortak bölmede ben çalıştırdım (Tesla T4, Colab).

**Önceki tahminim:** DINOv2'nin CLS belirteci ile yama ortalaması arasında fark olacağını bekledim, ama yönü önceden kesin değildi. CLS nesneye odaklanabilir. Ortalama arka planı da katar, ancak Caltech-101'de merkezdeki nesnenin dokusunu iyi taşıyabilir.

**Ölçtüğüm sonuç:** CLS iki ölçütte de daha iyiydi.
- P@10: 0,934 → 0,889 (−4,55 puan, Wilcoxon p < 0,001)
- Accuracy: 0,958 → 0,939 (−1,90 puan, McNemar p = 0,005)

Sınıf bazında CLS 52 sınıfta, ortalama 8 sınıfta önde, 17 sınıfta eşit. CLS'nin en büyük kazancı flamingo (+39,3), ibis ve sea_horse sınıflarında. Ortalamanın en büyük kazancı Faces_easy'de (+24,7).

**Açıklama:** Yama ortalaması her bölgeye eşit ağırlık verdiği için arka plan temsile giriyor. Gökyüzündeki futbol topu sorgusunda ortalama helikopter ve minare getirirken CLS topları buldu. Faces_easy'de durum tersine dönüyor: yüz görüntünün çoğunu kapladığında ortalama işe yarıyor, CLS ise bu sınıfı Faces ile karıştırıyor.

**Sonraki kontrolüm:** CLS ve yama ortalamasını birleştirmek (concat, 768 boyut), aynı bölmede ve aynı k ile. DINOv2 makalesindeki doğrusal değerlendirme bu birleşimi kullanıyor. Beklentim, birleşimin CLS'den biraz iyi olması ve özellikle Faces_easy gibi sınıflarda kazanç sağlaması. Bu kontrol henüz çalıştırılmadı.
