# Yapay zekâ beyanı

> Her üye kendi satırını kendisi beyan eder. Kullanmayan üye "Üretici yapay zekâ kullanmadım" yazar.

| Kişi | Araç | Kullanım amacı | Etkilediği dosya / hücre | Nasıl doğrulandı |
|---|---|---|---|---|
| Sıla Kangal | Claude Opus 5.5 (Anthropic) | Kod iskeleti ve modüller (`src/*.py`, `experiments/*.py`), 01–10 defterleri, grafik kodu, slayt düzeni, sonuç tablosu ve README taslağı | 01–10 defterlerinin bütün kod hücreleri; `slaytlar/`; `results/sonuc_tablosu.*`; `notlar/*.md` | Defterleri Colab'da (T4) kendim çalıştırdım. Bütün sayılar defter çıktılarından alındı. Kodda assertion'lar var: bölme hash'i, cache sırası ve etiketleri, her deneyde ortak sonucun birebir tekrar üretilmesi, Top-1 = 1-NN ve belirteç sayıları. Bu kontroller başarısız olursa defter durur. Sayıları slaytla ve CSV'lerle karşılaştırdım. |
| Ahmet Berkay Kantarcı | Claude Opus 5.5 (Anthropic) | D1 deneyinin her adımında: tasarım, kod, sonuçların yorumu, bireysel not | `notebooks/04_D1_komsu_sayisi.ipynb`, `results/d1_*.csv`, 9. slayt, `notlar/bireysel/Ahmet_Berkay_Kantarci_D1.md` | Nottaki ve slayttaki sayılar, ortak bölmede çalıştırılan defterin çıktısıyla (`results/d1_k.csv`, `d1_tests.csv`) karşılaştırıldı ve aynı |
| Zeynep Sare Evcil | [DOLDURUN] | | | |
| Fatma Zehra Avcu | [DOLDURUN] | | | |
| Burak İlyas Şahin | Claude Sonnet 5.5 (Anthropic) | D4 deneyinin her adımında: tasarım, kod, sonuçların yorumu, bireysel not | `notebooks/07_D4_cozunurluk.ipynb`, `results/d4_*.csv`, 5. slayt, `notlar/bireysel/Burak_Ilyas_Sahin_D4.md` | Nottaki ve slayttaki sayılar, ortak bölmede çalıştırılan defterin çıktısıyla (`results/d4_retrieval.csv`, `d4_tests.csv`, `d4_timing.csv`) karşılaştırıldı ve aynı; kendi bölmesindeki ilk çalıştırma aynı yönü verdi |

Hiçbir sonuç yapay zekâ tarafından üretilmedi ya da tahmin edilmedi. Bütün değerler çalıştırılan defterlerin çıktısıdır.
