"""Az ornekle siniflandirma (H2): k-NN ve dogrusal baslik (Logistic Regression) - K1.

Protokol:
  Secim asamasi : bellek = train (25/sinif), degerlendirme = val (5/sinif) -> k ve C secilir, dondurulur
  Son asama     : bellek = train+val (30/sinif), degerlendirme = query (15/sinif) -> bir kez raporlanir
Her iki yontem de ayni L2-normalize embedding'leri kullanir.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from .retrieval import prepare, similarity

K_GRID = (1, 3, 5, 7, 9, 11, 15, 20)          # D1'in 1, 5, 20 degerlerini de icerir
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)  # 100 sinirda secildigi icin genisletildi


def knn_predict(S: np.ndarray, y_mem: np.ndarray, k: int, n_classes: int) -> np.ndarray:
    """Cogunluk oyu; esitlikte benzerlik toplami en buyuk sinif secilir.

    sklearn esitlikte en kucuk etiketi secer (yanli); bu yuzden kendi uygulamamiz.
    """
    idx = np.argsort(-S, axis=1, kind="stable")[:, :k]
    labels = y_mem[idx]
    sims = np.take_along_axis(S, idx, axis=1)
    rows = np.repeat(np.arange(S.shape[0]), k)
    votes = np.zeros((S.shape[0], n_classes))
    simsum = np.zeros((S.shape[0], n_classes))
    np.add.at(votes, (rows, labels.ravel()), 1.0)
    np.add.at(simsum, (rows, labels.ravel()), sims.ravel())
    tied = votes == votes.max(axis=1, keepdims=True)
    return np.where(tied, simsum, -np.inf).argmax(axis=1)


def knn_eval(X_mem, y_mem, X_eval, y_eval, k: int, mode: str = "l2") -> dict:
    M, Q = prepare(X_mem, X_eval, mode)
    n_classes = int(max(y_mem.max(), y_eval.max())) + 1
    pred = knn_predict(similarity(Q, M), y_mem, k, n_classes)
    return {"acc": accuracy_score(y_eval, pred),
            "macro_f1": f1_score(y_eval, pred, average="macro"), "pred": pred}


def select_k(X_tr, y_tr, X_val, y_val, k_grid=K_GRID) -> tuple:
    """Dogrulama dogrulugu en yuksek k; esitlikte en kucuk k."""
    rows = [{"k": k, "val_acc": knn_eval(X_tr, y_tr, X_val, y_val, k)["acc"]} for k in k_grid]
    df = pd.DataFrame(rows)
    best = int(df.sort_values(["val_acc", "k"], ascending=[False, True]).iloc[0].k)
    return best, df


def _logreg(C: float, seed: int = 42) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=5000, random_state=seed)


def logreg_eval(X_tr, y_tr, X_eval, y_eval, C: float) -> dict:
    Xtr, Xev = prepare(X_tr, X_eval, "l2")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = _logreg(C).fit(Xtr, y_tr)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    pred = clf.predict(Xev)
    return {"acc": accuracy_score(y_eval, pred), "macro_f1": f1_score(y_eval, pred, average="macro"),
            "pred": pred, "converged": converged}


def select_C(X_tr, y_tr, X_val, y_val, c_grid=C_GRID) -> tuple:
    """Dogrulama dogrulugu en yuksek C; esitlikte en kucuk C (daha guclu duzenlileme)."""
    rows = []
    for c in c_grid:
        r = logreg_eval(X_tr, y_tr, X_val, y_val, c)
        rows.append({"C": c, "val_acc": r["acc"], "converged": r["converged"]})
    df = pd.DataFrame(rows)
    best = float(df.sort_values(["val_acc", "C"], ascending=[False, True]).iloc[0].C)
    return best, df
