import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List
from ...utils.video_io import read_video_frames

_TRANSFORMER_ENCODERS = {
    "clip-16", "clip-32", "xclip-16", "xclip-32", "dino-base", "dino-large",
}

class D3Model(nn.Module):
    def __init__(self, encoder_type: str = "xclip-16", loss_type: str = "l2", device: str = "cpu"):
        super().__init__()
        self.encoder_type = encoder_type.lower()
        self.loss_type = loss_type
        self.device = device
        self.encoder = self._build_encoder(self.encoder_type)
        self.encoder.eval()
        self.to(device)

    def _build_encoder(self, name: str) -> nn.Module:
        if name == "clip-16":
            from transformers import CLIPVisionModel
            return CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
        if name == "clip-32":
            from transformers import CLIPVisionModel
            return CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
        if name == "xclip-16":
            try:
                from transformers import XCLIPVisionModel
                return XCLIPVisionModel.from_pretrained("microsoft/xclip-base-patch16")
            except Exception:
                from transformers import CLIPVisionModel
                return CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
        if name == "dino-base":
            from transformers import AutoModel
            return AutoModel.from_pretrained("facebook/dinov2-base")
        if name == "resnet-18":
            import torchvision.models as models
            resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            return nn.Sequential(*list(resnet.children())[:-1])
        raise ValueError(f"Unknown encoder: {name}")

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        b, t, c, h, w = x.shape
        images = x.reshape(-1, c, h, w)
        if self.encoder_type in _TRANSFORMER_ENCODERS:
            out = self.encoder(images, output_hidden_states=True)
            features = out.pooler_output
        else:
            features = self.encoder(images)
            features = features.reshape(features.size(0), -1)
        features = features.reshape(b, t, -1)
        vec1, vec2 = features[:, :-1, :], features[:, 1:, :]
        dis_1st = F.cosine_similarity(vec1, vec2, dim=-1) if self.loss_type == "cos" else torch.norm(vec1 - vec2, p=2, dim=-1)
        dis_2nd = dis_1st[:, 1:] - dis_1st[:, :-1]
        return features, torch.mean(dis_2nd, dim=1), torch.std(dis_2nd, dim=1)

class D3Detector:
    DEFAULT_THRESHOLD = 2.5
    def __init__(self, encoder_name: str = "xclip-16", threshold: float = None, device: str = "cpu"):
        self.device = device
        self.encoder_name = encoder_name
        self.threshold = threshold or self.DEFAULT_THRESHOLD
        self.model = D3Model(encoder_type=encoder_name, device=device)

    def _preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        frame = cv2.resize(frame, (224, 224))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame).float() / 255.0
        tensor = tensor.permute(2, 0, 1)
        mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1), torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)
        return (tensor - mean) / std

    def predict_video(self, video_path: str, sample_frames: int = 16) -> Dict[str, Any]:
        frames = read_video_frames(video_path, sample_frames)
        # Convert PIL to numpy for internal processing
        frames_np = [np.array(f) for f in frames]
        if len(frames_np) < 3:
            return {"score": 0.5, "label": "UNKNOWN", "details": {"error": "Insufficient frames"}}
        tensors = torch.stack([self._preprocess_frame(f) for f in frames_np])
        batch = tensors.unsqueeze(0).to(self.device)
        _, _, volatility_tensor = self.model(batch)
        volatility = float(volatility_tensor.item())
        is_real = volatility > self.threshold
        fake_score = 1.0 / (1.0 + math.exp(1.5 * (volatility - self.threshold)))
        return {
            "score": fake_score,
            "label": "REAL" if is_real else "FAKE",
            "details": {"volatility": volatility, "threshold": self.threshold, "detector_type": "d3"}
        }
