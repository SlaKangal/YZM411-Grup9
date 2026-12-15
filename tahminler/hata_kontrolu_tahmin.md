# Hata incelemesi — sonraki kontrol için tahmin

Yazılma zamanı: 14.12.2026 19:54. Kontrol bu dosyadan sonra çalıştırıldı.

**Kontrol 1 (Faces ve Faces_easy tek sınıf sayılırsa):** DINOv2'nin Top-1 hatalarının yaklaşık üçte biri (17 hata) bu çiftten geldiği için, iki sınıf birleştirilince DINOv2'nin Top-1 değerinin yaklaşık 1,5 puan artmasını bekliyoruz. Bu etki iki sınıfa (77 sınıfın 2'si) sınırlı olduğundan P@10 artışının her modelde 1 puanın altında kalmasını bekliyoruz.

**Kontrol 2 (chair–windsor_chair ve crocodile–crocodile_head tek sınıf sayılırsa):** Bu çiftler ResNet-18'de en sık hatalar arasında yer aldığından, en büyük Top-1 kazancının ResNet-18'de (yaklaşık 1 puan) olmasını bekliyoruz. DINOv2'deki kazancın ise daha küçük kalmasını bekliyoruz.
