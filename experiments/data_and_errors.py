"""Veri seti gorselleri (fig01, fig02) ve arama hata analizi H4 (fig09) - Sorumlu: Fatma Zehra Avcu.

Hata analizi 02 defterinin kaydettigi retrieval_per_query_{model}.csv dosyalarini kullanir;
hicbir modeli yeniden calistirmaz.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src import config as C
from src import viz as V

GRAY = "#9a9a9a"


def plot_class_distribution(results_dir: Path, path: Path):
    cc = pd.read_csv(Path(results_dir) / "class_counts.csv").sort_values("n_images", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(cc))
    ax.bar(x, cc.n_images, width=0.8, color=[V.MODEL_COLORS["dinov2_s14"] if k else GRAY for k in cc.kept])
    ax.axhline(C.MIN_IMAGES_PER_CLASS, color=V.NAVY, lw=1.2, ls="--")
    ax.annotate(f"eşik: {C.MIN_IMAGES_PER_CLASS} görüntü", (len(cc) - 1, C.MIN_IMAGES_PER_CLASS), xytext=(0, 6),
                textcoords="offset points", ha="right", fontsize=9, color=V.NAVY)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([10, 20, 45, 100, 200, 400, 800]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}"))
    for i in list(range(4)):
        ax.annotate(cc.class_name.iloc[i], (i, cc.n_images.iloc[i]), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=V.TEXT, rotation=90, va="bottom")
    ax.set_ylim(top=cc.n_images.max() * 3.2)  # dondurulmus sinif adlari basliga binmesin
    ax.set_xticks([])
    ax.set_xlabel(f"{len(cc)} sınıf (görüntü sayısına göre sıralı)")
    ax.set_ylabel("Görüntü sayısı (log)")
    kept = int(cc.kept.sum())
    ax.set_title(f"Caltech-101 sınıf dağılımı · kullanılan {kept} sınıf (turkuaz), elenen {len(cc) - kept} (gri)")
    ax.grid(axis="x", visible=False)
    V.save(fig, path)
    return fig


def plot_examples(manifest: pd.DataFrame, path: Path, n: int = 12):
    rng = np.random.default_rng(C.SEED)
    n = min(n, manifest.class_name.nunique()) // 2 * 2 or 1
    classes = rng.choice(sorted(manifest.class_name.unique()), size=n, replace=False)
    fig, axes = plt.subplots(2 if n > 1 else 1, max(n // 2, 1), figsize=(2.0 * max(n // 2, 1), 4.6), squeeze=False)
    for ax, c in zip(axes.ravel(), classes):
        row = manifest[(manifest.class_name == c) & (manifest.split == "train")].iloc[0]
        ax.imshow(V._square(row.path))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(c, fontsize=9, color=V.TEXT)
    fig.suptitle(f"Örnek görüntüler (seed ile seçilmiş {n} sınıf)", fontsize=13, fontweight="bold", color=V.NAVY)
    fig.tight_layout()
    V.save(fig, path)
    return fig


def load_per_query(results_dir: Path, key: str) -> pd.DataFrame:
    df = pd.read_csv(Path(results_dir) / f"retrieval_per_query_{key}.csv")
    for col, typ in [("top10_ds_idx", int), ("top10_label", int), ("top10_sim", float)]:
        df[col] = df[col].astype(str).str.split().apply(lambda v: [typ(x) for x in v])
    return df


def confusions(manifest: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Top-1 hatalarinda sorgu sinifi -> ilk sonucun sinifi ciftleri (model basina sayim)."""
    names = manifest.drop_duplicates("label").set_index("label").class_name
    out = []
    for key in V.MODEL_ORDER:
        df = load_per_query(results_dir, key)
        wrong = df[df.top1 == 0]
        pairs = pd.DataFrame({"sorgu_sinifi": wrong.label.map(names),
                              "ilk_sonuc_sinifi": wrong.top10_label.str[0].map(names)})
        cnt = pairs.value_counts().rename("hata_sayisi").reset_index()
        cnt.insert(0, "model", V.MODEL_LABELS[key]); cnt.insert(0, "model_key", key)
        cnt["toplam_top1_hata"] = len(wrong)
        out.append(cnt)
    return pd.concat(out, ignore_index=True)


def plot_confusions(conf: pd.DataFrame, path: Path, n: int = 8):
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.42 * n + 1.6))
    for ax, key in zip(axes, V.MODEL_ORDER):
        c = conf[conf.model_key == key].head(n)[::-1]
        ax.barh(range(len(c)), c.hata_sayisi, color=V.MODEL_COLORS[key], height=0.65)
        ax.set_yticks(range(len(c)), [f"{a} → {b}" for a, b in zip(c.sorgu_sinifi, c.ilk_sonuc_sinifi)], fontsize=9)
        for i, v in enumerate(c.hata_sayisi):
            ax.annotate(str(v), (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#e7e7e7")
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        tot = conf[conf.model_key == key].toplam_top1_hata.iloc[0]
        ax.set_title(f"{V.MODEL_LABELS[key]} · {tot} Top-1 hatası", color=V.MODEL_COLORS[key])
        ax.set_xlabel("Hata sayısı")
    fig.suptitle("En sık karışan sınıf çiftleri (sorgu sınıfı → ilk sonucun sınıfı)",
                 fontsize=13, fontweight="bold", color=V.NAVY)
    fig.tight_layout()
    V.save(fig, path)
    return fig


def plot_success_failure(manifest: pd.DataFrame, results_dir: Path, key: str, path: Path, n_each: int = 2):
    """Bir model icin basarili (P@10 = 1) ve basarisiz (en dusuk P@10) arama ornekleri.

    Basarili ornekler seed ile rastgele; basarisizlar en dusuk P@10'lu sorgulardan seed ile secilir.
    """
    df = load_per_query(results_dir, key)
    path_of = dict(zip(manifest.ds_idx, manifest.path))
    names = manifest.drop_duplicates("label").set_index("label").class_name
    rng = np.random.default_rng(C.SEED)
    good = df[df.p_at_k == 1.0]
    bad = df[df.p_at_k == df.p_at_k.min()]
    picks = [("Başarılı", good.iloc[i]) for i in rng.choice(len(good), min(n_each, len(good)), replace=False)] + \
            [("Başarısız", bad.iloc[i]) for i in rng.choice(len(bad), min(n_each, len(bad)), replace=False)]
    rows = []
    for tag, r in picks:
        rows.append({"model_key": key, "label": tag, "color": V.OK_GREEN if tag == "Başarılı" else V.ERR_RED,
                     "query_path": path_of[r.ds_idx], "query_class": f"{names[r.label]} · P@10 {V.tr(r.p_at_k, 1)}",
                     "paths": [path_of[i] for i in r.top10_ds_idx[:5]], "sims": r.top10_sim[:5],
                     "correct": [l == r.label for l in r.top10_label[:5]],
                     "classes": [names[l] for l in r.top10_label[:5]]})
    return V.side_by_side(None, None, rows, path, f"{V.MODEL_LABELS[key]} · başarılı ve başarısız arama örnekleri")
