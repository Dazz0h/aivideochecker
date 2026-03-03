from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from ...types import ModalityResult

class TemporalArtifactAnalyzer(nn.Module):
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.attention = nn.MultiheadAttention(embed_dim, num_heads=8)
    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        x = frame_features.transpose(1, 2)
        x = self.temporal_conv(x).transpose(1, 2).transpose(0, 1)
        attn_out, _ = self.attention(x, x, x)
        return attn_out.transpose(0, 1).mean(dim=1)

class SpatialArtifactAnalyzer(nn.Module):
    def __init__(self, embed_dim: int = 768):
        super().__init__()
        self.spatial_attention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, embed_dim), nn.Sigmoid()
        )
    def forward(self, frame_features: torch.Tensor) -> torch.Tensor:
        return (frame_features * self.spatial_attention(frame_features)).mean(dim=1)

class IvyXDetector(nn.Module):
    _SIG_K, _TEMPORAL_BOUNDARY = 35.0, 0.82
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        super().__init__()
        self.device = device
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        for param in self.clip_model.parameters(): param.requires_grad = False
        self.to(device).eval()

    def forward(self, images: torch.Tensor) -> Dict[str, Any]:
        b, t = images.shape[:2]
        raw_feats = self.clip_model.vision_model(pixel_values=images.view(-1, *images.shape[2:])).pooler_output
        feats = torch.nn.functional.normalize(raw_feats, dim=-1).view(b, t, -1)
        temporal_sim = (feats[:,:-1,:] * feats[:,1:,:]).sum(-1).mean(-1) if t > 1 else torch.ones(b, device=self.device)
        spatial_anomaly = torch.tanh(torch.norm(feats - feats.mean(1, keepdim=True), dim=-1).mean(-1) * 2.0)
        combined = 0.7 * (1.0 - temporal_sim) + 0.3 * spatial_anomaly
        fake_scores = torch.sigmoid(self._SIG_K * (combined - (1.0 - self._TEMPORAL_BOUNDARY)))
        return {"fake_scores": fake_scores, "temporal_sim": temporal_sim, "spatial_anomaly": spatial_anomaly}

class IvyFakeDetector:
    def __init__(self, device: str = "cpu", num_frames: int = 16, threshold: float = 0.8):
        self.device, self.num_frames, self.threshold = device, num_frames, threshold
        self.model = IvyXDetector(device=device)

    def predict_video(self, video_path: str) -> Dict[str, Any]:
        from ...utils.video_io import read_video_frames
        frames = read_video_frames(video_path, self.num_frames)
        if not frames: return {"score": 0.0, "label": "UNKNOWN", "details": {"error": "No frames"}}
        inputs = torch.stack([self._preprocess(np.array(f)) for f in frames]).unsqueeze(0).to(self.device)
        output = self.model(inputs)
        score = float(output["fake_scores"].mean().item())
        return {
            "score": score, "label": "FAKE" if score > self.threshold else "REAL",
            "details": {"temporal_sim": float(output["temporal_sim"].item()), "spatial_anomaly": float(output["spatial_anomaly"].item()), "detector_type": "ivyfake"}
        }

    def _preprocess(self, frame: np.ndarray) -> torch.Tensor:
        frame = cv2.resize(frame, (224, 224))
        t = torch.from_numpy(frame).float().permute(2,0,1) / 255.0
        m, s = torch.tensor([0.481, 0.457, 0.408]).view(3,1,1), torch.tensor([0.268, 0.261, 0.275]).view(3,1,1)
        return (t - m) / s
