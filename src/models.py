"""Uc govdenin yuklenmesi, on islemesi ve embedding cikarimi (K5).

Her model kendi on islemesini kullanir (ders slayti 69: "On isleme secilen agirlikla uyumlu mu?").
Butun modeller donmus, eval() modunda ve yalnizca inference_mode altinda calistirilir.
"""
import platform
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

MODEL_SPECS = {
    "resnet18": {
        "display": "ResNet-18 (ImageNet denetimli)",
        "learning": "Denetimli: ImageNet-1k sinif etiketleri",
        "source": "torchvision",
        "weights_id": "ResNet18_Weights.IMAGENET1K_V1",
        "pools": ("avgpool",),
        "dim": 512,
        "resolutions": (224, 448),
        "license": "BSD-3-Clause (torchvision)",
        "license_source": "https://github.com/pytorch/vision/blob/main/LICENSE",
    },
    "dinov2_s14": {
        "display": "DINOv2-S/14 (self-supervised)",
        "learning": "Self-supervised: etiketsiz self-distillation (DINO + iBOT)",
        "source": "huggingface",
        "weights_id": "facebook/dinov2-small",
        "pools": ("cls", "mean"),
        "dim": 384,
        "resolutions": (224, 448),
        "license": "Apache-2.0",
        "license_source": "https://huggingface.co/facebook/dinov2-small",
    },
    "clip_b16": {
        "display": "CLIP ViT-B/16 (gorsel kodlayici)",
        "learning": "Goruntu-metin kontrastif ogrenme (dogal dil denetimi)",
        "source": "huggingface",
        "weights_id": "openai/clip-vit-base-patch16",
        "pools": ("proj",),
        "dim": 512,
        "resolutions": (224, 448),
        "license": "MIT (OpenAI CLIP)",
        "license_source": "https://github.com/openai/CLIP/blob/main/LICENSE",
    },
}

# Ortak baseline'da kullanilan embedding turu [Onerimiz]
BASELINE_POOL = {"resnet18": "avgpool", "dinov2_s14": "cls", "clip_b16": "proj"}
BASELINE_RES = 224


def _check(key: str, res: int) -> None:
    if key not in MODEL_SPECS:
        raise KeyError(f"Bilinmeyen model: {key}. Secenekler: {list(MODEL_SPECS)}")
    if res not in MODEL_SPECS[key]["resolutions"]:
        raise ValueError(f"{key} icin desteklenen cozunurlukler: {MODEL_SPECS[key]['resolutions']}")


def build_transform(key: str, res: int = BASELINE_RES):
    """Modele ozgu on isleme.

    - ResNet-18: agirlikla gelen resmi donusum (resize 256, crop 224, ImageNet ortalamasi).
    - DINOv2: HF islemcisinin esdegeri (kisa kenar res*256/224 bicubic, merkez kirpma res,
      ImageNet ortalamasi). HF islemcisi 448'i 224'e kirpacagi icin torchvision ile kuruldu;
      boyut, cikarim sirasinda assertion ile denetlenir (D4).
    - CLIP: kisa kenar 224 bicubic, merkez kirpma 224, CLIP ortalamasi.
    """
    _check(key, res)
    if key == "resnet18":
        from torchvision.models import ResNet18_Weights
        if res == 224:
            return ResNet18_Weights.IMAGENET1K_V1.transforms()  # resmi donusum (baseline)
        # D4: ayni donusum ailesi, olcekli (kisa kenar res*256/224, merkez kirpma res)
        return T.Compose([
            T.Resize(int(round(res * 256 / 224)), interpolation=InterpolationMode.BILINEAR, antialias=True),
            T.CenterCrop(res),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    if key == "dinov2_s14":
        return T.Compose([
            T.Resize(int(round(res * 256 / 224)), interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.CenterCrop(res),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize(res, interpolation=InterpolationMode.BICUBIC, antialias=True),
        T.CenterCrop(res),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def load_backbone(key: str, device) -> nn.Module:
    """Modeli yukler, agirliklari dondurur ve eval() moduna alir."""
    _check(key, MODEL_SPECS[key]["resolutions"][0])
    if key == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Identity()  # siniflandirma basligini kaldir: cikti = 512 boyutlu avgpool
    elif key == "dinov2_s14":
        from transformers import AutoModel
        model = AutoModel.from_pretrained(MODEL_SPECS[key]["weights_id"])
    else:
        from transformers import CLIPVisionModelWithProjection
        model = CLIPVisionModelWithProjection.from_pretrained(MODEL_SPECS[key]["weights_id"])
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval().to(device)


def forward_pools(key: str, model: nn.Module, x: torch.Tensor) -> dict:
    """Bir batch icin modelin tum embedding turlerini dondurur."""
    if key == "resnet18":
        return {"avgpool": model(x)}
    if key == "dinov2_s14":
        hs = model(pixel_values=x).last_hidden_state  # [B, 1 + n_reg + N, 384], son LayerNorm sonrasi
        n_reg = int(getattr(model.config, "num_register_tokens", 0) or 0)
        p = model.config.patch_size
        n_patches = (x.shape[-2] // p) * (x.shape[-1] // p)
        assert hs.shape[1] == 1 + n_reg + n_patches, (
            f"Token sayisi beklenmiyor: {hs.shape[1]} != 1 + {n_reg} + {n_patches}")
        return {
            "cls": hs[:, 0],
            "mean": hs[:, 1 + n_reg:].mean(dim=1),  # CLS ve register token'lari haric
        }
    if x.shape[-1] == 224:
        return {"proj": model(pixel_values=x).image_embeds}
    # D4: 224 disinda CLIP'in konum gommeleri interpolasyonla uyarlanir
    out = model(pixel_values=x, interpolate_pos_encoding=True)
    p = model.config.patch_size
    n_patches = (x.shape[-2] // p) * (x.shape[-1] // p)
    assert out.last_hidden_state.shape[1] == 1 + n_patches, (
        f"CLIP belirtec sayisi beklenmiyor: {out.last_hidden_state.shape[1]} != 1 + {n_patches}")
    return {"proj": out.image_embeds}


def n_patch_tokens(key: str, res: int):
    """D4 icin: (res / yama)^2. DINOv2-S/14: 256 -> 1024; CLIP ViT-B/16: 196 -> 784; ResNet: yama yok."""
    patch = {"dinov2_s14": 14, "clip_b16": 16}.get(key)
    return None if patch is None else (res // patch) ** 2


def model_metadata(key: str, model: nn.Module) -> dict:
    """Yonergedeki 'her govdenin surumu ve lisansi' gereksinimi icin."""
    import torchvision
    spec = MODEL_SPECS[key]
    meta = {
        "model_key": key,
        "model": spec["display"],
        "ogrenme": spec["learning"],
        "agirlik": spec["weights_id"],
        "embedding_boyutu": spec["dim"],
        "parametre_sayisi_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "lisans": spec["license"],
        "lisans_kaynagi": spec["license_source"],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "python": platform.python_version(),
    }
    if spec["source"] == "huggingface":
        import transformers
        meta["transformers"] = transformers.__version__
        meta["hf_commit"] = hf_commit(spec["weights_id"]) or getattr(model.config, "_commit_hash", None)
    return meta


def hf_commit(repo_id: str):
    """Yerel HF onbellegindeki indirilmis agirligin commit kimligi (transformers 5 uyumlu)."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id, local_files_only=True)).name
    except Exception:
        return None
