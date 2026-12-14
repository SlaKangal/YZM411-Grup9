# D2 · Tahmin (çalıştırmadan önce)

**Deney:** D2 · Normalizasyon: ham / L2 / merkezleme + L2 · Ölçüt: Precision@10 (kontrol sorguları)
**Sorumlu:** Zeynep Sare Evcil
**Skor fonksiyonu:** Üç koşulda da nokta çarpımı. L2 sonrası nokta çarpımı kosinüse eşittir. Ham koşulda kosinüs kullanılsaydı sonuç L2 ile birebir aynı çıkardı.

**Tahmin:** Ham vektörlerde nokta çarpımı vektör uzunluğundan etkileneceği için, üç gövdede de Precision@10 ham koşulda L2'den düşük çıkacak. Merkezleme + L2, L2'ye göre küçük bir artış sağlayacak. Bu artış en çok, ReLU sonrası vektörleri tamamen pozitif olan ResNet-18'de görülecek.
