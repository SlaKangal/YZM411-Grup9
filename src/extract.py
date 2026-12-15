"""Embedding cikarimi ve Drive cache'i (K5).

Cache dosyasi: {model}_r{cozunurluk}_{pooling}_{bolum}.npz
Icerik: emb (HAM, normalize edilmemis float32), label, ds_idx, manifest_hash.
Normalizasyon cache'e uygulanmaz; D2 ham vektorlere ihtiyac duyar.
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import manifest_hash, split_frame

try:  # torch Colab'da her zaman var; bu blok yalnizca torch'suz ortamlarda testi mumkun kilar
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object


class ImageListDataset(_TorchDataset):
    """Manifestteki yollari sirasi bozulmadan okur; (tensor, ds_idx) dondurur."""

    def __init__(self, paths, ids, transform):
        self.paths, self.ids, self.transform = list(paths), [int(i) for i in ids], transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")  # Caltech-101'de gri tonlamali goruntuler var
        return self.transform(img), self.ids[i]


def cache_file(cache_dir: Path, key: str, res: int, pool: str, split: str) -> Path:
    return Path(cache_dir) / f"{key}_r{res}_{pool}_{split}.npz"


def _hash_ok(path: Path, mhash: str) -> bool:
    try:
        with np.load(path) as z:
            return str(z["manifest_hash"]) == mhash
    except Exception:
        return False


def _atomic_savez(path: Path, **arrays) -> None:
    """Colab baglantisi koparsa yarim dosya kalmasin diye once gecici dosyaya yaz."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def extract_and_cache(key: str, res: int, manifest: pd.DataFrame, cache_dir: Path, device,
                      batch_size: int = None, num_workers: int = 2, overwrite: bool = False) -> dict:
    """Manifestteki tum goruntuler icin embedding cikarir ve bolum bazinda kaydeder.

    Ayni (model, cozunurluk, bolme) icin cache zaten varsa hicbir sey hesaplamaz.
    """
    import torch
    from torch.utils.data import DataLoader

    from .models import MODEL_SPECS, build_transform, forward_pools, load_backbone

    spec = MODEL_SPECS[key]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    mhash = manifest_hash(manifest)
    targets = {(p, s): cache_file(cache_dir, key, res, p, s) for p in spec["pools"] for s in C.SPLITS}

    if not overwrite and all(f.is_file() and _hash_ok(f, mhash) for f in targets.values()):
        print(f"[cache] {key} r{res}: zaten var, atlandi.")
        return targets

    if batch_size is None:
        batch_size = 64 if res <= 224 else 32
    model = load_backbone(key, device)
    loader = DataLoader(
        ImageListDataset(manifest.path, manifest.ds_idx, build_transform(key, res)),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    feats = {p: [] for p in spec["pools"]}
    order = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for x, ids in loader:
            assert tuple(x.shape[-2:]) == (res, res), f"Girdi {tuple(x.shape[-2:])}, beklenen {res}x{res}"
            out = forward_pools(key, model, x.to(device, non_blocking=True))
            for p in spec["pools"]:
                feats[p].append(out[p].float().cpu())
            order.append(ids)
    elapsed = time.perf_counter() - t0

    order = torch.cat(order).numpy()
    assert np.array_equal(order, manifest.ds_idx.to_numpy()), "Goruntu sirasi bozuldu!"
    labels = manifest.label.to_numpy()
    split_arr = manifest.split.to_numpy()
    for p in spec["pools"]:
        F = torch.cat(feats[p]).numpy().astype(np.float32)
        assert F.shape == (len(manifest), spec["dim"]), f"{key}/{p} boyutu {F.shape}, beklenen (*, {spec['dim']})"
        assert np.isfinite(F).all(), f"{key}/{p} icinde NaN/Inf var"
        for s in C.SPLITS:
            m = split_arr == s
            _atomic_savez(targets[(p, s)], emb=F[m], label=labels[m], ds_idx=order[m],
                          manifest_hash=mhash, model=key, res=res, pool=p, split=s)
    print(f"[cache] {key} r{res}: {len(manifest)} goruntu, {elapsed:.1f} sn "
          f"(kaba sure; D4 icin ayri ve dikkatli olcum yapilacak).")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return targets


def load_embeddings(cache_dir: Path, key: str, res: int, pool: str, splits, manifest: pd.DataFrame):
    """Cache'ten okur ve manifestle birebir eslestigini dogrular.

    splits: 'query' gibi tek bolum ya da ('train', 'val') gibi birlesim (= 30'luk bellek).
    Donus: X (ham float32), y (etiket), ds_idx.
    """
    if isinstance(splits, str):
        splits = (splits,)
    mhash = manifest_hash(manifest)
    Xs, ys, ids = [], [], []
    for s in splits:
        f = cache_file(cache_dir, key, res, pool, s)
        if not f.is_file():
            raise FileNotFoundError(f"Cache yok: {f}. Once extract_and_cache calistirin.")
        with np.load(f) as z:
            if str(z["manifest_hash"]) != mhash:
                raise ValueError(f"{f.name} farkli bir bolmeyle uretilmis; overwrite=True ile yeniden cikarin.")
            Xs.append(z["emb"]); ys.append(z["label"]); ids.append(z["ds_idx"])
    X, y, ids = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ids)
    ref = split_frame(manifest, splits)
    assert np.array_equal(ids, ref.ds_idx.to_numpy()), "Cache sirasi manifestle uyusmuyor!"
    assert np.array_equal(y, ref.label.to_numpy()), "Cache etiketleri manifestle uyusmuyor!"
    return X, y, ids


def cache_report(cache_dir: Path) -> pd.DataFrame:
    """Cache klasorundeki her dosyanin boyutunu ve ozetini listeler."""
    rows = []
    for f in sorted(Path(cache_dir).glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            rows.append({
                "dosya": f.name, "model": str(z["model"]), "res": int(z["res"]),
                "pool": str(z["pool"]), "bolum": str(z["split"]),
                "n": z["emb"].shape[0], "boyut": z["emb"].shape[1],
                "ort_norm": float(np.linalg.norm(z["emb"], axis=1).mean()),
                "manifest_hash": str(z["manifest_hash"]),
            })
    return pd.DataFrame(rows)
