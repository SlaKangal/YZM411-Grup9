"""t-SNE gorsellestirmesi (fig10) - Sorumlu: Burak Ilyas Sahin.

Yonerge: 10 sinifin gommelerini t-SNE ile iki boyuta indirin; YALNIZ GORSEL, OLCUT DEGIL.
- 10 sinif seed ile secilir ve uc modelde AYNI siniflar kullanilir (performansa bakip secmek yok).
- Noktalar: bu 10 sinifin bellek (30) + sorgu (15) goruntuleri = 450 nokta; L2-normalize embedding.
- t-SNE ayarlari uc modelde ayni (perplexity 30, PCA ile baslatma, seed 42).
t-SNE yerel komsuluklari korur; kumeler arasi mesafeler ve kume boyutlari anlam tasimaz.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import extract as E
from src import models as M
from src import retrieval as R
from src import viz as V

N_CLASSES = 10
PERPLEXITY = 30
# 10 sinif icin hicbir palet tum renk ciftlerini ayirt edilebilir kilamaz; bu yuzden kimlik
# renk + isaretci + kume ortasina yazilan sinif adi ile birlikte kodlanir (yalnizca renge dayanmaz).
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#14213D", "#8c8c8c"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]


def pick_classes(manifest: pd.DataFrame) -> list:
    rng = np.random.default_rng(C.SEED)
    labels = sorted(manifest.label.unique())
    return sorted(rng.choice(labels, size=N_CLASSES, replace=False).tolist())


def run(manifest: pd.DataFrame, cache_dir: Path) -> dict:
    from sklearn.manifold import TSNE
    chosen = pick_classes(manifest)
    out = {}
    for key in V.MODEL_ORDER:
        X, y, _ = E.load_embeddings(cache_dir, key, M.BASELINE_RES, M.BASELINE_POOL[key],
                                    ("train", "val", "query"), manifest)
        keep = np.isin(y, chosen)
        Z = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca", random_state=C.SEED).fit_transform(R.l2n(X[keep]))
        out[key] = (Z, y[keep])
    names = manifest.drop_duplicates("label").set_index("label").class_name
    return {"emb": out, "classes": chosen, "names": {c: names[c] for c in chosen}}


def plot(res: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, key in zip(axes, V.MODEL_ORDER):
        Z, y = res["emb"][key]
        for i, c in enumerate(res["classes"]):
            m = y == c
            ax.scatter(Z[m, 0], Z[m, 1], s=22, c=COLORS[i], marker=MARKERS[i], edgecolors="white", linewidths=0.4,
                       label=res["names"][c])
        import matplotlib.patheffects as pe
        for i, c in enumerate(res["classes"]):
            m = y == c
            cx, cy = np.median(Z[m, 0]), np.median(Z[m, 1])
            ax.annotate(res["names"][c], (cx, cy), ha="center", va="center", fontsize=8, color=V.TEXT,
                        path_effects=[pe.withStroke(linewidth=3, foreground="white")])
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#c2c2c2")
        ax.set_title(V.MODEL_LABELS[key], color=V.MODEL_COLORS[key])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, markerscale=1.4)
    fig.suptitle(f"t-SNE · aynı {N_CLASSES} sınıf, 450 görüntü (yalnızca görselleştirme, performans ölçütü değildir)",
                 fontsize=13, fontweight="bold", color=V.NAVY)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    V.save(fig, path)
    return fig
