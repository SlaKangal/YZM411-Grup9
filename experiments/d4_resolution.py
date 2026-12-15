"""D4 - Goruntu cozunurlugunun etkisi: 224 ve 448 piksel, uc model (Sorumlu: Burak Ilyas Sahin).

Bagimsiz degisken : girdi cozunurlugu (224 / 448)
Bagimli degiskenler: Precision@10, ilk sonuc (Top-1), cikarim suresi (ms/goruntu), GPU bellek tepe degeri
Sabit tutulanlar  : model ve embedding turu (baseline), ayni on isleme ailesi, ayni bolme ve sorgular,
                    bellek 30/sinif, L2 + kosinus; sure olcumunde ayni goruntuler, ayni batch, fp32
Yama sayisi: DINOv2-S/14 (224/14)^2 = 256 -> 1024; CLIP ViT-B/16 (224/16)^2 = 196 -> 784; ResNet-18 yama yok.
Yonerge D4'u DINOv2'nin yama sayisi uzerinden tanimlar; uc model, yonergenin iki okumasini da karsilar.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import extract as E
from src import models as M
from src import retrieval as R
from src import stats as S
from src import viz as V

RESOLUTIONS = (224, 448)
MODELS = ("dinov2_s14", "clip_b16", "resnet18")   # DINOv2 once: yonergenin odagi


def run_retrieval(manifest: pd.DataFrame, cache_dir: Path, results_dir: Path) -> dict:
    base = pd.read_csv(Path(results_dir) / "retrieval_main.csv").set_index("model_key")
    rows, tests = [], []
    for key in MODELS:
        pool = M.BASELINE_POOL[key]
        per = {}
        for res in RESOLUTIONS:
            Xm, ym, _ = E.load_embeddings(cache_dir, key, res, pool, ("train", "val"), manifest)
            Xq, yq, _ = E.load_embeddings(cache_dir, key, res, pool, "query", manifest)
            r = R.evaluate_retrieval(Xm, ym, Xq, yq, mode="l2", k=10)
            per[res] = r["per_query"]
            lo, hi = R.bootstrap_ci(r["per_query"].p_at_k.values)
            rows.append({"model_key": key, "model": V.MODEL_LABELS[key], "cozunurluk": res,
                         "yama_sayisi": M.n_patch_tokens(key, res), "precision_at_10": r["p_at_k"],
                         "p10_ci_low": lo, "p10_ci_high": hi, "top1": r["top1"]})
        assert abs(rows[-2]["precision_at_10"] - base.loc[key, "precision_at_10"]) < 1e-9, \
            f"{key}: 224 sonucu ortak sonucla tutarsiz"
        tests.append({"model_key": key, "model": V.MODEL_LABELS[key], "metrik": "Precision@10",
                      **S.paired_compare(per[224].p_at_k.values, per[448].p_at_k.values, binary=False)})
        tests.append({"model_key": key, "model": V.MODEL_LABELS[key], "metrik": "Top-1",
                      **S.paired_compare(per[224].top1.values, per[448].top1.values, binary=True)})
    return {"table": pd.DataFrame(rows), "tests": pd.DataFrame(tests)}


def benchmark(manifest: pd.DataFrame, device, n_images: int = 256, batch_size: int = 32,
              warmup: int = 5, repeats: int = 5) -> pd.DataFrame:
    """Yalnizca modelin ileri gecisini olcer (veri yukleme ve on isleme haric).

    - Ayni n_images sorgu goruntusu once on islenir ve GPU'ya tasinir; disk ve CPU olcume girmez.
    - warm-up: ilk cagrilarda cuDNN cekirdek secimi ve bellek ayirma yapilir, olcume alinmaz.
    - torch.cuda.synchronize: GPU asenkron calisir; senkronize etmeden olculen sure yalnizca
      islerin kuyruga atilma suresidir.
    """
    import torch
    from src.extract import ImageListDataset
    from src.models import build_transform, forward_pools, load_backbone
    q = manifest[manifest.split == "query"].head(n_images)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    rows = []
    for key in MODELS:
        model = load_backbone(key, device)
        for res in RESOLUTIONS:
            ds = ImageListDataset(q.path, q.ds_idx, build_transform(key, res))
            X = torch.stack([ds[i][0] for i in range(len(ds))])
            assert tuple(X.shape[-2:]) == (res, res), f"{key}: on isleme {res} uretmedi: {tuple(X.shape)}"
            batches = [X[i:i + batch_size].to(device) for i in range(0, len(X), batch_size)]
            with torch.inference_mode():
                forward_pools(key, model, batches[0])   # belirtec sayisi kontrolu forward_pools icinde
                for _ in range(warmup):
                    forward_pools(key, model, batches[0])
                sync()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                times = []
                for _ in range(repeats):
                    sync()
                    t0 = time.perf_counter()
                    for b in batches:
                        forward_pools(key, model, b)
                    sync()
                    times.append(time.perf_counter() - t0)
            peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else np.nan
            ms = np.array(times) / len(X) * 1000
            rows.append({"model_key": key, "model": V.MODEL_LABELS[key], "cozunurluk": res,
                         "yama_sayisi": M.n_patch_tokens(key, res), "cihaz": str(device),
                         "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                         "n_goruntu": len(X), "batch": batch_size, "tekrar": repeats,
                         "ms_goruntu_medyan": float(np.median(ms)), "ms_goruntu_min": float(ms.min()),
                         "ms_goruntu_max": float(ms.max()), "goruntu_saniye": float(1000 / np.median(ms)),
                         "gpu_bellek_tepe_MB": float(peak)})
            del batches, X
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df["sure_orani_448_224"] = df.groupby("model_key").ms_goruntu_medyan.transform(lambda v: v / v.iloc[0])
    return df


def plot(ret: dict, bench: pd.DataFrame, path: Path):
    """Sol: P@10 (224 ve 448, %95 GA). Sag: ms/goruntu. Renk modeli, desen cozunurlugu gosterir."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    t = ret["table"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    w = 0.36
    for i, key in enumerate(MODELS):
        for j, res in enumerate(RESOLUTIONS):
            r = t[(t.model_key == key) & (t.cozunurluk == res)].iloc[0]
            x = i + (j - 0.5) * (w + 0.03)
            a1.bar(x, r.precision_at_10, width=w, color=V.MODEL_COLORS[key], hatch="///" if res == 448 else None,
                   edgecolor="white", linewidth=0)
            a1.errorbar(x, r.precision_at_10, yerr=[[r.precision_at_10 - r.p10_ci_low], [r.p10_ci_high - r.precision_at_10]],
                        fmt="none", ecolor=V.TEXT, elinewidth=1, capsize=3)
            a1.annotate(V.tr(r.precision_at_10), (x, r.p10_ci_high), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8, color=V.TEXT)
            b = bench[(bench.model_key == key) & (bench.cozunurluk == res)].iloc[0]
            a2.bar(x, b.ms_goruntu_medyan, width=w, color=V.MODEL_COLORS[key], hatch="///" if res == 448 else None,
                   edgecolor="white", linewidth=0)
            lab = V.tr(b.ms_goruntu_medyan, 1) + (f"\n×{V.tr(b.sure_orani_448_224, 1)}" if res == 448 else "")
            a2.annotate(lab, (x, b.ms_goruntu_medyan), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8, color=V.TEXT)
    for ax in (a1, a2):
        ax.set_xticks(range(len(MODELS)), [V.MODEL_LABELS[k] for k in MODELS])
    a1.set_ylim(0, 1.1)
    a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: V.tr(v, 1)))
    a1.set_ylabel("Precision@10")
    a1.set_title("Precision@10 ve %95 GA", pad=10)
    a2.set_ylim(0, bench.ms_goruntu_medyan.max() * 1.3)
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: V.tr(v, 0)))
    a2.set_ylabel("ms / görüntü (medyan)")
    a2.set_title(f"Çıkarım süresi · {bench.gpu.iloc[0]}, batch {bench.batch.iloc[0]}", pad=10)
    fig.legend(handles=[Patch(facecolor="#9a9a9a", label="224 px"),
                        Patch(facecolor="#9a9a9a", hatch="///", edgecolor="white", label="448 px")],
               loc="lower center", ncol=2, frameon=False)
    fig.suptitle("D4 · Çözünürlük: başarı ve maliyet (üç model)", fontsize=13, fontweight="bold", color=V.NAVY)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    V.save(fig, path)
    return fig
