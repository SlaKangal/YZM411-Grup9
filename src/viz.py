"""Ortak grafik stili (K1) ve yan yana arama gorseli (K2).

Kurallar: model renkleri butun grafiklerde sabit; dogru eslesme yesil, yanlis kirmizi cerceve;
PNG 300 dpi. Renk paleti renk korlugu ayrimi icin dogrulandi (ResNet turuncu, DINOv2 turkuaz, CLIP mavi).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

MODEL_ORDER = ("resnet18", "dinov2_s14", "clip_b16")
MODEL_LABELS = {"resnet18": "ResNet-18", "dinov2_s14": "DINOv2-S/14", "clip_b16": "CLIP ViT-B/16"}
MODEL_COLORS = {"resnet18": "#E76F51", "dinov2_s14": "#2A9D8F", "clip_b16": "#3A5A98"}
NAVY = "#14213D"
OK_GREEN = "#2E9E44"
ERR_RED = "#D62828"
TEXT = "#222222"
MUTED = "#666666"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
        "axes.labelcolor": TEXT, "axes.edgecolor": "#c2c2c2", "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
    })


def tr(v: float, nd: int = 3) -> str:
    """Turkce ondalik gosterim: 0.812 -> 0,812"""
    return f"{v:.{nd}f}".replace(".", ",")


def _tr_axis(ax) -> None:
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: tr(v, 1)))


def save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def bar_by_model(values: dict, title: str, ylabel: str, path: Path, ci: dict = None, ylim=(0, 1)):
    """Uc model icin tek metrik. values/ci: {model_key: deger / (alt, ust)}."""
    keys = [k for k in MODEL_ORDER if k in values]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(keys))
    vals = [values[k] for k in keys]
    bars = ax.bar(x, vals, width=0.55, color=[MODEL_COLORS[k] for k in keys])
    if ci:
        lo = [values[k] - ci[k][0] for k in keys]
        hi = [ci[k][1] - values[k] for k in keys]
        ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=4)
    for b, v in zip(bars, vals):
        ax.annotate(tr(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 6 if not ci else 14),
                    textcoords="offset points", ha="center", color=TEXT, fontsize=10)
    ax.set_xticks(x, [MODEL_LABELS[k] for k in keys])
    ax.set_ylim(*ylim)
    _tr_axis(ax)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    save(fig, path)
    return fig


def grouped_methods(table, metric: str, title: str, ylabel: str, path: Path, ylim=(0, 1.1),
                    methods=("k-NN", "LogReg"), hatches=None, labels=None, method_col: str = "method"):
    """Model basina yan yana kosullar: renk modeli, desen kosulu gosterir.

    methods: kosullarin sirasi; hatches: {kosul: desen}; labels: {kosul: lejant etiketi}.
    """
    hatches = hatches or {"k-NN": None, "LogReg": "///"}
    labels = labels or {"k-NN": "k-NN", "LogReg": "Logistic Regression"}
    keys = [k for k in MODEL_ORDER if k in set(table.model_key)]
    n = len(methods)
    fig, ax = plt.subplots(figsize=(7.6 if n > 2 else 7.2, 4.4))
    w = 0.8 / n
    for j, m in enumerate(methods):
        off = (j - (n - 1) / 2) * w
        for i, k in enumerate(keys):
            v = float(table[(table.model_key == k) & (table[method_col] == m)][metric].iloc[0])
            ax.bar(i + off, v, width=w - 0.03, color=MODEL_COLORS[k], hatch=hatches.get(m),
                   edgecolor="white", linewidth=0)
            ax.annotate(tr(v), (i + off, v), xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=8 if n > 2 else 9, color=TEXT)
    ax.set_xticks(range(len(keys)), [MODEL_LABELS[k] for k in keys])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#9a9a9a", hatch=hatches.get(m), edgecolor="white", label=labels.get(m, m))
                       for m in methods], loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=n)
    ax.set_ylim(*ylim)
    ax.set_yticks([t for t in ax.get_yticks() if t <= 1.0 + 1e-9])
    _tr_axis(ax)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=12)
    save(fig, path)
    return fig


def line_by_model(x, values: dict, title: str, xlabel: str, ylabel: str, path: Path, ci: dict = None,
                  ylim=None, xticks=None):
    """Model basina cizgi (D1 komsu sayisi, D3 ogrenme egrisi). values/ci: {model: [...]} / {model: (alt[], ust[])}."""
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for k in [m for m in MODEL_ORDER if m in values]:
        ax.plot(x, values[k], color=MODEL_COLORS[k], lw=2, marker="o", ms=8,
                mec="white", mew=2, label=MODEL_LABELS[k], zorder=3)
        if ci:
            ax.fill_between(x, ci[k][0], ci[k][1], color=MODEL_COLORS[k], alpha=0.15, lw=0)
        ax.annotate(tr(values[k][-1]), (x[-1], values[k][-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_xticks(xticks if xticks is not None else x)
    ax.set_xlim(min(x) - (max(x) - min(x)) * 0.05, max(x) + (max(x) - min(x)) * 0.15)
    if ylim:
        ax.set_ylim(ylim[0], min(ylim[1] + 0.008, 1.01) if ylim[1] >= 1 else ylim[1])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: tr(v, 3).rstrip("0").rstrip(",")))
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    save(fig, path)
    return fig


def _square(path: str, size: int = 224) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        s = min(im.size)
        left, top = (im.width - s) // 2, (im.height - s) // 2
        return im.crop((left, top, left + s, top + s)).resize((size, size))


def side_by_side(query_path, query_class, rows: list, path: Path, title: str = None):
    """Ders slayti 58 bicimi: solda sorgu, sagda ilk 5 sonuc, altinda kosinus degeri.

    rows: [{"model_key", "paths", "sims", "correct", "classes"}] - her model bir satir.
    Istege bagli "label" ve "color" anahtarlari satir basligini degistirir (or. D5: CLS / yama ortalamasi).
    Istege bagli "query_path" ve "query_class" her satira farkli sorgu koyar (hata analizi).
    """
    n = len(rows[0]["paths"])
    fig, axes = plt.subplots(len(rows), n + 1, figsize=(2.1 * (n + 1), 2.55 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(rows):
        ax = axes[r, 0]
        ax.imshow(_square(row.get("query_path", query_path)))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(NAVY); sp.set_linewidth(3)
        ax.set_title("Sorgu" if r == 0 else "", fontsize=10, color=NAVY)
        ax.set_ylabel(row.get("label", MODEL_LABELS[row["model_key"]]), fontsize=11, fontweight="bold",
                      color=row.get("color", MODEL_COLORS[row["model_key"]]))
        if "query_class" in row:
            ax.set_xlabel(row["query_class"], fontsize=8, color=MUTED)
        elif r == len(rows) - 1:
            ax.set_xlabel(query_class, fontsize=8, color=MUTED)
        for c in range(n):
            ax = axes[r, c + 1]
            ax.imshow(_square(row["paths"][c]))
            ax.set_xticks([]); ax.set_yticks([])
            col = OK_GREEN if row["correct"][c] else ERR_RED
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(col); sp.set_linewidth(4)
            ax.set_xlabel("cos " + tr(row['sims'][c], 2) + f"\n{row['classes'][c]}",
                          fontsize=8, color=TEXT)
            if r == 0:
                ax.set_title(f"#{c + 1}", fontsize=10, color=NAVY)
    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", color=NAVY)
    fig.tight_layout()
    save(fig, path)
    return fig
