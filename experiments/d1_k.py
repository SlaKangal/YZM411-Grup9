"""D1 - Komsu sayisinin etkisi: k = 1, 5, 20 (Sorumlu: Ahmet Berkay Kantarci).

Bagimsiz degisken : k-NN'deki komsu sayisi k
Bagimli degisken  : kontrol sorgularinda k-NN Accuracy (+ Macro-F1)
Sabit tutulanlar  : uc model, baseline embedding'leri (224 px), ayni bolme ve sorgular,
                    bellek 30/sinif, L2 + kosinus, cogunluk oyu + benzerlikle esitlik bozma
Not: k = 1, 5, 20 yonergede verilmis degerlerdir; bu deney k SECMEZ. Baseline k yalnizca
dogrulamayla secilmisti (02 defteri); buradaki kontrol sonuclari yalnizca raporlanir.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import classify as K
from src import extract as E
from src import models as M
from src import retrieval as R
from src import stats as S
from src import viz as V

K_VALUES = (1, 5, 20)


def run(manifest: pd.DataFrame, cache_dir: Path, results_dir: Path) -> dict:
    hp = json.loads((Path(results_dir) / "baseline_hparams.json").read_text())
    base_cls = pd.read_csv(Path(results_dir) / "classification_main.csv")
    base_ret = pd.read_csv(Path(results_dir) / "retrieval_main.csv").set_index("model_key")
    rows, tests, checks = [], [], []
    for key in V.MODEL_ORDER:
        pool = M.BASELINE_POOL[key]
        Xm, ym, _ = E.load_embeddings(cache_dir, key, M.BASELINE_RES, pool, ("train", "val"), manifest)
        Xq, yq, _ = E.load_embeddings(cache_dir, key, M.BASELINE_RES, pool, "query", manifest)
        correct = {}
        for k in sorted(set(K_VALUES) | {hp[key]["k"]}):
            r = K.knn_eval(Xm, ym, Xq, yq, k)
            correct[k] = (r["pred"] == yq).astype(float)
            lo, hi = R.bootstrap_ci(correct[k])
            rows.append({"model_key": key, "model": V.MODEL_LABELS[key], "k": k,
                         "deney_degeri": k in K_VALUES, "baseline_k": k == hp[key]["k"],
                         "accuracy": r["acc"], "acc_ci_low": lo, "acc_ci_high": hi, "macro_f1": r["macro_f1"]})
        # Tutarlilik: baseline k ve k=1 ortak sonuclari birebir tekrar uretmeli
        b = base_cls[(base_cls.model_key == key) & (base_cls.method == "k-NN")].accuracy.iloc[0]
        checks.append((key, "baseline k", correct[hp[key]["k"]].mean(), b))
        checks.append((key, "k=1 = Top-1", correct[1].mean(), base_ret.loc[key, "top1"]))
        for a, bk in [(1, 5), (5, 20)]:
            tests.append({"model_key": key, "model": V.MODEL_LABELS[key], "karsilastirma": f"k={bk} - k={a}",
                          **S.paired_compare(correct[a], correct[bk], binary=True)})
    for key, what, got, ref in checks:
        assert abs(got - ref) < 1e-9, f"{key} {what}: {got} != {ref} (ortak sonuclarla tutarsiz)"
    return {"table": pd.DataFrame(rows), "tests": pd.DataFrame(tests)}


def plot(res: dict, results_dir: Path, path: Path):
    t = res["table"][res["table"].deney_degeri]
    vals = {k: g.sort_values("k").accuracy.tolist() for k, g in t.groupby("model_key")}
    ci = {k: (g.sort_values("k").acc_ci_low.tolist(), g.sort_values("k").acc_ci_high.tolist())
          for k, g in t.groupby("model_key")}
    lo = min(min(v[0]) for v in ci.values()) - 0.02
    return V.line_by_model(list(K_VALUES), vals, "D1 · Komşu sayısının etkisi (kontrol sorguları)",
                           "Komşu sayısı k", "k-NN Accuracy", path, ci=ci, ylim=(lo, 1.0))


def plot_val_curve(results_dir: Path, path: Path):
    """Ek: dogrulama egrisi (k nasil secildi?). Yedek slayt icin."""
    v = pd.read_csv(Path(results_dir) / "knn_val_selection.csv")
    vals = {k: g.sort_values("k").val_acc.tolist() for k, g in v.groupby("model_key")}
    x = sorted(v.k.unique())
    lo = v.val_acc.min() - 0.02
    return V.line_by_model(x, vals, "Doğrulama kümesinde k seçimi (bellek 25/sınıf, val 5/sınıf)",
                           "Komşu sayısı k", "Doğrulama Accuracy", path, ylim=(lo, 1.0))
