from __future__ import annotations
import warnings
from dataclasses import dataclass
import torch
import torch.nn as nn

@dataclass
class EncoderInfo:
    name: str
    embed_dim: int
    image_size: int

def _try_build_dinov3() -> tuple[nn.Module, EncoderInfo] | None:
    try:
        import timm
    except ImportError:
        return None
    candidates = ["vit_base_patch16_dinov3.lvd1689m", "vit_base_patch16_dinov3", "vit_base_patch14_dinov2"]
    for name in candidates:
        try:
            model = timm.create_model(name, pretrained=True, num_classes=0)
            embed_dim = getattr(model, "num_features", None) or getattr(model, "embed_dim", None) or 768
            return model, EncoderInfo(name=f"timm:{name}", embed_dim=int(embed_dim), image_size=224)
        except Exception:
            continue
    return None

def _build_resnet50_fallback() -> tuple[nn.Module, EncoderInfo]:
    from torchvision.models import resnet50, ResNet50_Weights
    backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    return backbone, EncoderInfo(name="torchvision:resnet50", embed_dim=2048, image_size=224)

class FrameEncoder(nn.Module):
    def __init__(self, device: str = "cpu", layernorm_tuning: bool = True):
        super().__init__()
        built = _try_build_dinov3()
        if built is None:
            warnings.warn("DINOv3 not available; using ResNet50 fallback.")
            model, info = _build_resnet50_fallback()
            self.is_dinov3 = False
        else:
            model, info = built
            self.is_dinov3 = True
        self.model, self.info = model, info
        self.image_size, self.embed_dim = info.image_size, info.embed_dim
        for p in self.model.parameters(): p.requires_grad = False
        if self.is_dinov3 and layernorm_tuning:
            for m in self.model.modules():
                if isinstance(m, nn.LayerNorm):
                    for p in m.parameters(): p.requires_grad = True
        self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.model(x)
        return torch.nn.functional.normalize(emb, dim=-1)
