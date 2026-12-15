"""Benzer goruntu arama (H1) ve normalizasyon secenekleri (D2) - K2.

Benzerlik her zaman islenmis vektorlerin NOKTA CARPIMIdir:
  - "l2"        : L2 normalizasyonundan sonra nokta carpimi = kosinus benzerligi (baseline)
  - "raw"       : ham vektorlerin nokta carpimi (vektor uzunlugu skoru etkiler)
  - "center_l2" : bellek ortalamasi cikarilip L2 -> merkezlenmis kosinus
Merkezleme ortalamasi YALNIZCA bellekten hesaplanir; sorgu verisi hicbir istatistige girmez.
"""
import numpy as np
import pandas as pd

NORM_MODES = ("raw", "l2", "center_l2")


def l2n(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), eps)


def prepare(X_mem: np.ndarray, X_q: np.ndarray, mode: str = "l2"):
    """Bellek ve sorgu vektorlerine ayni donusumu uygular."""
    if mode == "raw":
        return X_mem.astype(np.float32), X_q.astype(np.float32)
    if mode == "l2":
        return l2n(X_mem), l2n(X_q)
    if mode == "center_l2":
        mu = X_mem.mean(axis=0, keepdims=True)  # sizinti yok: yalnizca bellek
        return l2n(X_mem - mu), l2n(X_q - mu)
    raise ValueError(f"Bilinmeyen mod: {mode}. Secenekler: {NORM_MODES}")


def similarity(Q: np.ndarray, M: np.ndarray) -> np.ndarray:
    """[n_sorgu, n_bellek] benzerlik matrisi."""
    return Q @ M.T


def topk(S: np.ndarray, k: int) -> np.ndarray:
    """Her satir icin en benzer k bellek indeksini azalan sirayla dondurur (esitlikte kararli)."""
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def evaluate_retrieval(X_mem, y_mem, X_q, y_q, mode: str = "l2", k: int = 10):
    """Precision@k ve Top-1 dogrulugu.

    Precision@10 = ilk 10 sonuctan sorguyla ayni siniftan olanlarin orani (sorgular uzerinden ortalama).
    Top-1 = ilk sonucun dogru sinif olma orani.
    Bellekte sinif basina 30 goruntu oldugu icin P@10 = 1 ulasilabilir bir ust sinirdir.
    """
    M, Q = prepare(X_mem, X_q, mode)
    S = similarity(Q, M)
    idx = topk(S, k)
    hits = y_mem[idx] == y_q[:, None]
    per_query = pd.DataFrame({
        "p_at_k": hits.mean(axis=1),
        "top1": hits[:, 0].astype(float),
    })
    return {
        "p_at_k": float(per_query.p_at_k.mean()),
        "top1": float(per_query.top1.mean()),
        "per_query": per_query,
        "top_idx": idx,
        "top_sim": np.take_along_axis(S, idx, axis=1),
    }


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42):
    """Sorgular uzerinden yeniden ornekleme ile ortalamanin %95 guven araligi [Onerimiz]."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
