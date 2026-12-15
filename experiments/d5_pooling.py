"""D5 - Gomme turunun etkisi: DINOv2 CLS belirteci ve yama ortalamasi (Sorumlu: Sila Kangal).

Bagimsiz degisken : embedding turu (CLS / yama ortalamasi)
Bagimli degiskenler: Precision@10, k-NN Accuracy (+ Macro-F1)
Sabit tutulanlar  : DINOv2-S/14, 224 piksel, ayni bolme ve sorgular, bellek 30/sinif,
                    L2 + kosinus, k = baseline'da (yalnizca val ile) secilen DINOv2 degeri
Her iki embedding de AYNI ileri gecisten (ayni ag, ayni goruntu) alinmistir.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import classify as K
from src import config as C
from src import extract as E
from src import retrieval as R
from src import viz as V

KEY = "dinov2_s14"
RES = 224
POOLS = ("cls", "mean")
POOL_LABELS = {"cls": "CLS belirteci", "mean": "Yama ortalamasi"}
POOL_LABELS_TR = {"cls": "CLS belirteci", "mean": "Yama ortalaması"}
TEAL = V.MODEL_COLORS[KEY]


def paired_compare(a: np.ndarray, b: np.ndarray, binary: bool, n_boot: int = 5000, seed: int = C.SEED) -> dict:
    """Ayni sorgular uzerinde eslestirilmis karsilastirma (fark = b - a).

    - %95 GA: eslestirilmis bootstrap (ayni sorgu iki kosulda birlikte orneklenir).
    - Test: accuracy (0/1) icin kesin McNemar (uyusmayan ciftler uzerinde binom testi);
      P@10 icin Wilcoxon isaretli sira testi (sifir farklar atilir).
    Eslestirme onemli: sorgu zorlugundan gelen varyans farkta birbirini goturur.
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
            "n_sorgu": int(len(d)), "mean_daha_iyi": n_b, "cls_daha_iyi": n_a, "esit": int((d == 0).sum())}


def run(manifest: pd.DataFrame, cache_dir: Path, hparams_path: Path) -> dict:
    hp = json.loads(Path(hparams_path).read_text())[KEY]
    assert hp["pooling"] == "cls" and hp["res"] == RES, "Baseline DINOv2 ayari beklenenden farkli."
    k = int(hp["k"])
    per, rows = {}, []
    for pool in POOLS:
        Xm, ym, idm = E.load_embeddings(cache_dir, KEY, RES, pool, ("train", "val"), manifest)
        Xq, yq, idq = E.load_embeddings(cache_dir, KEY, RES, pool, "query", manifest)
        r = R.evaluate_retrieval(Xm, ym, Xq, yq, mode="l2", k=10)
        kn = K.knn_eval(Xm, ym, Xq, yq, k)
        correct = (kn["pred"] == yq).astype(float)
        per[pool] = {"p10": r["per_query"].p_at_k.values, "correct": correct, "y_q": yq, "id_q": idq,
                     "y_mem": ym, "id_mem": idm, "top_idx": r["top_idx"], "top_sim": r["top_sim"]}
        p_lo, p_hi = R.bootstrap_ci(r["per_query"].p_at_k.values)
        a_lo, a_hi = R.bootstrap_ci(correct)
        rows.append({"pooling": pool, "embedding": POOL_LABELS[pool], "k": k,
                     "precision_at_10": r["p_at_k"], "p10_ci_low": p_lo, "p10_ci_high": p_hi,
                     "knn_accuracy": kn["acc"], "acc_ci_low": a_lo, "acc_ci_high": a_hi,
                     "knn_macro_f1": kn["macro_f1"], "top1": r["top1"]})
    assert np.array_equal(per["cls"]["id_q"], per["mean"]["id_q"]), "Iki kosulda sorgular ayni olmali."
    table = pd.DataFrame(rows)

    diff = pd.DataFrame([
        {"metrik": "Precision@10", **paired_compare(per["cls"]["p10"], per["mean"]["p10"], binary=False)},
        {"metrik": "k-NN Accuracy", **paired_compare(per["cls"]["correct"], per["mean"]["correct"], binary=True)},
    ])

    y = per["cls"]["y_q"]
    per_class = (pd.DataFrame({"label": y, "cls": per["cls"]["p10"], "mean": per["mean"]["p10"]})
                 .groupby("label").mean())
    per_class["fark_mean_eksi_cls"] = per_class["mean"] - per_class["cls"]
    names = manifest.drop_duplicates("label").set_index("label").class_name
    per_class["sinif"] = per_class.index.map(names)
    per_class = per_class.sort_values("fark_mean_eksi_cls")
    return {"table": table, "diff": diff, "per_class": per_class, "per": per, "k": k}


def plot_main(res: dict, path: Path):
    """Sol: iki kosulun degerleri ve %95 GA. Sag: eslestirilmis fark (yama ortalamasi - CLS)."""
    t, d = res["table"].set_index("pooling"), res["diff"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
    metrics = [("precision_at_10", "p10_ci_low", "p10_ci_high", "Precision@10"),
               ("knn_accuracy", "acc_ci_low", "acc_ci_high", f"k-NN Accuracy (k={res['k']})")]
    for i, (m, lo, hi, lab) in enumerate(metrics):
        for j, pool in enumerate(POOLS):
            x = i + (j - 0.5) * 0.28
            v = t.loc[pool, m]
            a1.errorbar(x, v, yerr=[[v - t.loc[pool, lo]], [t.loc[pool, hi] - v]], fmt="o" if pool == "cls" else "s",
                        ms=9, color=TEAL, mfc=TEAL if pool == "cls" else "white", mew=2, capsize=4, elinewidth=1.4)
            a1.annotate(V.tr(v), (x, t.loc[pool, hi]), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=9, color=V.TEXT)
    a1.set_xticks([0, 1], [m[3] for m in metrics])
    a1.set_xlim(-0.6, 1.6)
    lo_all = min(t[["p10_ci_low", "acc_ci_low"]].min()) - 0.01
    hi_all = max(t[["p10_ci_high", "acc_ci_high"]].max()) + 0.015
    a1.set_ylim(lo_all, hi_all)
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: V.tr(v, 2)))
    from matplotlib.lines import Line2D
    a1.legend(handles=[Line2D([], [], marker="o", ls="", color=TEAL, ms=8, label=POOL_LABELS_TR["cls"]),
                       Line2D([], [], marker="s", ls="", color=TEAL, mfc="white", mew=2, ms=8,
                              label=POOL_LABELS_TR["mean"])], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    a1.set_title("Değerler ve %95 güven aralığı")
    a1.text(0.0, -0.3, "Eksen sıfırdan başlamıyor: noktalar arasındaki fark büyütülmüş görünür.",
            transform=a1.transAxes, fontsize=8, color=V.MUTED)

    for i, r in enumerate(d.itertuples()):
        a2.errorbar(r.fark, i, xerr=[[r.fark - r.ga_alt], [r.ga_ust - r.fark]], fmt="D", color=V.NAVY,
                    ms=8, capsize=4, elinewidth=1.4)
        a2.annotate(f"{V.tr(r.fark * 100, 2)} puan", (r.ga_ust, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=V.TEXT)
    a2.axvline(0, color="#9a9a9a", lw=1.2, ls="--")
    a2.set_yticks(range(len(d)), d.metrik)
    a2.set_ylim(-0.6, len(d) - 0.4)
    a2.grid(axis="x", color="#e7e7e7"); a2.grid(axis="y", visible=False)
    a2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: V.tr(v * 100, 1)))
    a2.set_xlabel("Yama ortalaması − CLS (puan)")
    a2.set_title("Eşleştirilmiş fark")
    fig.suptitle("D5 · DINOv2-S/14: CLS belirteci ve yama ortalaması", fontsize=13, fontweight="bold", color=V.NAVY)
    fig.tight_layout()
    V.save(fig, path)
    return fig


def plot_per_class(res: dict, path: Path, n: int = 8):
    """En cok kazanan ve kaybeden siniflar (sinif basina 15 sorgunun P@10 ortalamasi)."""
    pc = res["per_class"]
    sel = pd.concat([pc.head(n), pc.tail(n)]).drop_duplicates("sinif")
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(sel) + 1.2))
    cols = [TEAL if v > 0 else "#9a9a9a" for v in sel.fark_mean_eksi_cls]
    ax.barh(range(len(sel)), sel.fark_mean_eksi_cls * 100, color=cols, height=0.65)
    ax.set_yticks(range(len(sel)), sel.sinif)
    ax.axvline(0, color=V.TEXT, lw=0.8)
    ax.grid(axis="x", color="#e7e7e7"); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: V.tr(v, 1)))
    ax.set_xlabel("P@10 farkı: yama ortalaması − CLS (puan)\nTurkuaz: yama ortalaması daha iyi · Gri: CLS daha iyi")
    ax.set_title(f"Sınıf bazında fark (en uç {n} + {n} sınıf, sınıf başına 15 sorgu)")
    V.save(fig, path)
    return fig


def most_divergent_query(res: dict) -> int:
    """Iki kosulun P@10'u en cok ayristigi sorgu (esitlikte seed ile)."""
    d = np.abs(res["per"]["mean"]["p10"] - res["per"]["cls"]["p10"])
    cand = np.flatnonzero(d == d.max())
    return int(res["per"]["cls"]["id_q"][np.random.default_rng(C.SEED).choice(cand)])


def plot_query(res: dict, manifest: pd.DataFrame, query_ds_idx: int, path: Path):
    name_of = dict(zip(manifest.ds_idx, manifest.class_name))
    path_of = dict(zip(manifest.ds_idx, manifest.path))
    qpos = int(np.flatnonzero(res["per"]["cls"]["id_q"] == query_ds_idx)[0])
    rows = []
    for pool in POOLS:
        o = res["per"][pool]
        top = o["top_idx"][qpos, :5]
        rows.append({"model_key": KEY, "label": POOL_LABELS_TR[pool], "color": TEAL if pool == "cls" else V.NAVY,
                     "paths": [path_of[i] for i in o["id_mem"][top]], "sims": o["top_sim"][qpos, :5],
                     "correct": o["y_mem"][top] == o["y_q"][qpos],
                     "classes": [name_of[i] for i in o["id_mem"][top]]})
    return V.side_by_side(path_of[query_ds_idx], name_of[query_ds_idx], rows, path,
                          "D5 · Aynı sorgu: CLS ve yama ortalaması (ayrıştıkları bir örnek)")
