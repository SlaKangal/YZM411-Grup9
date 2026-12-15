"""Eslestirilmis karsilastirmalar (ayni sorgular, iki kosul) - butun deneyler ortak kullanir."""
import numpy as np

from . import config as C


def paired_compare(a, b, binary: bool, n_boot: int = 5000, seed: int = C.SEED) -> dict:
    """fark = b - a. %95 GA: eslestirilmis bootstrap.

    Test: 0/1 dogruluk icin kesin McNemar (uyusmayan ciftler uzerinde binom testi);
    surekli/oransal degerler (or. P@10) icin Wilcoxon isaretli sira testi (sifir farklar atilir).
    """
    from scipy.stats import binomtest, wilcoxon
    d = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    n_b, n_a = int((d > 0).sum()), int((d < 0).sum())
    if binary:
        test = "McNemar (kesin)"
        p = binomtest(n_b, n_a + n_b, 0.5).pvalue if n_a + n_b else 1.0
    else:
        test = "Wilcoxon isaretli sira"
        nz = d[d != 0]
        p = wilcoxon(nz).pvalue if len(nz) else 1.0
    return {"fark": float(d.mean()), "ga_alt": float(np.quantile(boots, 0.025)),
            "ga_ust": float(np.quantile(boots, 0.975)), "test": test, "p": float(p),
            "n_sorgu": int(len(d)), "b_daha_iyi": n_b, "a_daha_iyi": n_a, "esit": int((d == 0).sum())}
