"""YZM 411 - Grup 9 ortak ayarlari.

Bu dosyadaki degerler tum grubun baseline'idir. Degistirmeden once gruba haber verin:
degisen bir deger tum cache'leri ve sonuclari gecersiz kilar.
"""
import os
import random
from pathlib import Path

import numpy as np

# ---- Yonergeden gelen sabitler -------------------------------------------
SEED = 42                       # [Onerimiz] yonerge yalnizca "sabit tohum" diyor
MIN_IMAGES_PER_CLASS = 45       # en az 45 goruntulu siniflar
N_TRAIN = 25                    # gelistirme egitimi
N_VAL = 5                       # dogrulama
N_QUERY = 15                    # kontrol sorgusu
N_MEMORY = N_TRAIN + N_VAL      # son degerlendirmedeki bellek = 30
N_PER_CLASS = N_MEMORY + N_QUERY  # sinif basina kullanilan goruntu = 45
EXCLUDED_CLASSES = ("BACKGROUND_Google",)
SPLITS = ("train", "val", "query")

# Smoke test: ilk 5 sinif, ayni secim kurali (ayni goruntuler)
SMOKE_N_CLASSES = 5

# ---- Yollar ---------------------------------------------------------------
# Kurulum hucresi YZM411_PROJECT_DIR ortam degiskenini Drive klasorune ayarlar.
PROJECT_DIR = Path(os.environ.get("YZM411_PROJECT_DIR", str(Path.cwd() / "YZM411_Grup9")))
# Goruntuler hiz icin Colab'in yerel diskinde tutulur (Drive FUSE yavastir).
LOCAL_DATA_ROOT = Path(os.environ.get(
    "YZM411_LOCAL_DATA",
    "/content/data" if Path("/content").is_dir() else str(PROJECT_DIR / "data"),
))
ARCHIVE_DIR = PROJECT_DIR / "data_archive"   # 101_ObjectCategories.tar.gz yedegi (Drive)
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"


def cache_dir(smoke: bool = False) -> Path:
    """Smoke ve tam veri cache'leri asla karismasin diye ayri klasorler."""
    return PROJECT_DIR / ("cache_smoke" if smoke else "cache")


def manifest_path(smoke: bool = False) -> Path:
    return RESULTS_DIR / ("split_manifest_smoke.csv" if smoke else "split_manifest.csv")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
