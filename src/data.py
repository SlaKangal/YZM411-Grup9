"""Veri hatti: Caltech-101 hazirlama, filtreleme, bolme ve dogrulama.

Bu modul torch gerektirmez (torchvision yalnizca veri setini acarken ice aktarilir).
"""
import hashlib
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ARCHIVE_NAME = "101_ObjectCategories.tar.gz"

MANUAL_DOWNLOAD_HELP = f"""
torchvision indirmesi basarisiz oldu (Google Drive kotasi sik gorulen bir nedendir).
Elle cozum:
  1) https://data.caltech.edu/records/mzrjq-6wc02 adresinden caltech-101.zip dosyasini indirin.
  2) Zip'in icindeki {ARCHIVE_NAME} dosyasini Drive'da su klasore koyun:
       {C.ARCHIVE_DIR}
  3) Bu hucreyi yeniden calistirin; arsiv otomatik olarak acilacak.
"""


def _extract(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    with tarfile.open(archive) as tf:
        tf.extractall(dest, **kwargs)


def prepare_caltech(local_root: Path = C.LOCAL_DATA_ROOT, archive_dir: Path = C.ARCHIVE_DIR) -> Path:
    """Goruntuleri yerel diske hazirlar; ilk basarili indirmede arsivi Drive'a yedekler.

    Sira: (1) yerelde varsa kullan, (2) Drive yedeginden ac, (3) torchvision ile indir.
    Dondurulen klasor torchvision'un bekledigi 'caltech101' klasorudur.
    """
    base = Path(local_root) / "caltech101"
    img_dir = base / "101_ObjectCategories"
    archive = Path(archive_dir) / ARCHIVE_NAME
    if img_dir.is_dir():
        print(f"[veri] Yerel kopya hazir: {img_dir}")
    elif archive.is_file():
        print(f"[veri] Drive yedeginden aciliyor: {archive}")
        _extract(archive, base)
    else:
        print("[veri] torchvision ile indiriliyor...")
        from torchvision.datasets import Caltech101
        try:
            Caltech101(root=str(local_root), target_type="category", download=True)
        except Exception as exc:  # indirme hatasini anlasilir bir mesaja cevir
            raise RuntimeError(MANUAL_DOWNLOAD_HELP) from exc
        downloaded = base / ARCHIVE_NAME
        if downloaded.is_file():
            Path(archive_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, archive)
            print(f"[veri] Arsiv Drive'a yedeklendi: {archive}")
    if not img_dir.is_dir():
        raise FileNotFoundError(f"{img_dir} bulunamadi.\n{MANUAL_DOWNLOAD_HELP}")
    return base


def load_caltech(local_root: Path = C.LOCAL_DATA_ROOT):
    """torchvision.datasets.Caltech101 nesnesini indirmeden acar (yalnizca indeks icin)."""
    from torchvision.datasets import Caltech101
    return Caltech101(root=str(local_root), target_type="category", download=False)


def image_path(ds, i: int) -> Path:
    """torchvision'un __getitem__ icinde kullandigi yolun aynisi."""
    return Path(ds.root) / "101_ObjectCategories" / ds.categories[ds.y[i]] / f"image_{ds.index[i]:04d}.jpg"


def class_counts(ds) -> pd.DataFrame:
    """Her sinifin toplam goruntu sayisi ve projede kullanilip kullanilmadigi."""
    y = np.asarray(ds.y)
    counts = np.bincount(y, minlength=len(ds.categories))
    df = pd.DataFrame({
        "class_id": np.arange(len(ds.categories)),
        "class_name": list(ds.categories),
        "n_images": counts,
    })
    df["kept"] = (df.n_images >= C.MIN_IMAGES_PER_CLASS) & ~df.class_name.isin(C.EXCLUDED_CLASSES)
    return df


def build_manifest(ds, seed: int = C.SEED, smoke: bool = False) -> pd.DataFrame:
    """Sinif basina 45 goruntu secip 25 train / 5 val / 15 query olarak boler.

    - Her sinif kendi RNG'sini (seed, class_id) ile kullanir: bir sinifin secimi
      diger siniflardan bagimsizdir; smoke testteki 5 sinif tam veridekiyle ayni goruntulere sahiptir.
    - rank_in_class 0-24 train, 25-29 val, 30-44 query. D3'teki ic ice bellek
      alt kumeleri (5 < 15 < 30) bu siraya gore alinir.
    """
    assert not set(C.EXCLUDED_CLASSES) & set(ds.categories), \
        "BACKGROUND_Google listede olmamali (torchvision bunu cikarir)."
    y = np.asarray(ds.y)
    cc = class_counts(ds)
    kept_ids = cc.loc[cc.kept, "class_id"].tolist()
    if smoke:
        kept_ids = kept_ids[: C.SMOKE_N_CLASSES]
    rows = []
    for label, cid in enumerate(kept_ids):
        idx = np.flatnonzero(y == cid)
        rng = np.random.default_rng([seed, int(cid)])
        chosen = rng.permutation(idx)[: C.N_PER_CLASS]
        for rank, di in enumerate(chosen):
            split = "train" if rank < C.N_TRAIN else ("val" if rank < C.N_MEMORY else "query")
            rows.append({
                "ds_idx": int(di),
                "class_id": int(cid),
                "class_name": ds.categories[cid],
                "label": label,
                "split": split,
                "rank_in_class": rank,
                "path": str(image_path(ds, int(di))),
            })
    return pd.DataFrame(rows)


def validate_manifest(df: pd.DataFrame, check_files: bool = True) -> None:
    """Yonergedeki butun bolme kurallarini assertion ile dogrular."""
    sets = {s: set(df.loc[df.split == s, "ds_idx"]) for s in C.SPLITS}
    for a in C.SPLITS:
        for b in C.SPLITS:
            if a < b:
                assert not (sets[a] & sets[b]), f"{a} ve {b} kesisiyor!"
    assert df.ds_idx.is_unique, "Ayni goruntu iki kez secilmis."
    assert df.path.is_unique, "Ayni dosya yolu iki kez var."
    assert not df.class_name.isin(C.EXCLUDED_CLASSES).any(), "BACKGROUND_Google sizmis."
    n_classes = df.label.nunique()
    assert sorted(df.label.unique()) == list(range(n_classes)), "Etiketler 0..C-1 araliginda degil."
    expected = {"train": C.N_TRAIN, "val": C.N_VAL, "query": C.N_QUERY}
    per = df.groupby(["label", "split"]).size().unstack(fill_value=0)
    for s, n in expected.items():
        assert (per[s] == n).all(), f"Her sinifta {n} {s} goruntusu olmali."
    assert (df.groupby("label").class_id.nunique() == 1).all(), "Etiket-sinif eslesmesi bozuk."
    if check_files:
        missing = [p for p in df.path if not Path(p).is_file()]
        assert not missing, f"{len(missing)} dosya bulunamadi, ornek: {missing[:3]}"
    print(f"[dogrulama] OK: {n_classes} sinif, {len(df)} goruntu, kumeler kesismiyor.")


def manifest_hash(df: pd.DataFrame) -> str:
    """Cache'in hangi bolmeyle uretildigini damgalar; bolme degisirse eski cache reddedilir."""
    key = "|".join(f"{i}:{s}" for i, s in zip(df.ds_idx, df.split))
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def split_frame(df: pd.DataFrame, splits) -> pd.DataFrame:
    """Istenen bolumleri verilen sirayla birlestirir (or. ('train','val') = bellek)."""
    if isinstance(splits, str):
        splits = (splits,)
    return pd.concat([df[df.split == s] for s in splits], ignore_index=True)


def summarize(ds, df: pd.DataFrame) -> pd.DataFrame:
    """Raporlanacak sinif ve goruntu sayilari."""
    cc = class_counts(ds)
    rows = [
        ("Caltech-101 sinif sayisi (BACKGROUND_Google haric)", len(cc)),
        ("Toplam goruntu (BACKGROUND_Google haric)", int(cc.n_images.sum())),
        (f"En az {C.MIN_IMAGES_PER_CLASS} goruntulu sinif sayisi", int(cc.kept.sum())),
        ("Elenen sinif sayisi", int((~cc.kept).sum())),
        ("Projede kullanilan sinif sayisi", int(df.label.nunique())),
        ("Projede kullanilan goruntu sayisi", len(df)),
    ] + [(f"{s} goruntu sayisi", int((df.split == s).sum())) for s in C.SPLITS]
    return pd.DataFrame(rows, columns=["olcu", "deger"])


def save_manifest(df: pd.DataFrame, smoke: bool = False) -> Path:
    path = C.manifest_path(smoke)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_manifest(smoke: bool = False) -> pd.DataFrame:
    return pd.read_csv(C.manifest_path(smoke))
