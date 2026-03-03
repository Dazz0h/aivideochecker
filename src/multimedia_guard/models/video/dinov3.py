from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List
import torch
import torch.nn as nn
from .dinov3_head import LinearProbe
from .dinov3_encoder import FrameEncoder
from ...utils.preprocess import build_preprocess

@dataclass
class PredictDetails:
    per_frame_fake_probs: List[float]
    instability: float
    avg_confidence: float
    frame_count: int

class DINOv3Detector(nn.Module):
    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.encoder = FrameEncoder(device=device, layernorm_tuning=True)
        self.head = LinearProbe(input_dim=self.encoder.embed_dim, num_classes=2, normalize_inputs=True)
        self.preprocess = build_preprocess(image_size=self.encoder.image_size)
        self.to(device)

    def forward(self, images: torch.Tensor):
        x = self.encoder(images)
        head_output = self.head(x)
        return head_output.logits_labels, head_output.l2_embeddings

    @torch.no_grad()
    def predict_video(self, frames: torch.Tensor) -> Dict[str, Any]:
        """frames: [T,3,H,W] tensor"""
        self.eval()
        frames = frames.to(self.device)
        logits, _ = self.forward(frames)
        probs = torch.softmax(logits, dim=-1)[:, 1]
        per_frame = probs.cpu().tolist()
        score = float(probs.mean().item())
        instability = float(probs.std(unbiased=False).item())
        # Apply aggressive non-linear scaling to polarize the result (move away from 0.5)
        # s' = 0.5 + sign(s-0.5) * (2*|s-0.5|)^0.7 / 2 (Power scaling)
        diff = score - 0.5
        score = 0.5 + (1.0 if diff >= 0 else -1.0) * (pow(abs(diff) * 2.0, 0.7) / 2.0)
        score = max(0.01, min(0.99, score))
        
        confidence = float(abs(score - 0.5) * 2.0)
        details = PredictDetails(
            per_frame_fake_probs=[float(x) for x in per_frame],
            instability=instability,
            avg_confidence=confidence,
            frame_count=int(probs.numel()),
        )
        return {
            "score": score,
            "label": "FAKE" if score > 0.5 else "REAL",
            "details": details.__dict__,
            "type": "dinov3"
        }
