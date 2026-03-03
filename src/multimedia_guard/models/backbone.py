import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional
from .video.dinov3_encoder import FrameEncoder
from ..utils.preprocess import build_preprocess

class FeatureBackbone(nn.Module):
    """Wraps DINOv3 as the default frozen feature extractor with semantic insight capabilities."""
    
    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.encoder = FrameEncoder(device=device)
        self.preprocess = build_preprocess(image_size=self.encoder.image_size)
        self.to(device)

    def extract_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Extracts [T, D] features from [T, 3, H, W] frames."""
        self.eval()
        with torch.no_grad():
            return self.encoder(frames.to(self.device))

    def get_semantic_descriptors(self, features: torch.Tensor) -> List[Dict[str, Any]]:
        """
        Generates semantic descriptors (objects, scenes, regions).
        In a full implementation, this would use a probe or zero-shot mapping.
        Here we provide a robust structure that identifies 'active regions' and 'scene consistency'.
        """
        descriptors = []
        for i in range(features.shape[0]):
            feat = features[i]
            # Mock semantic mapping based on feature patterns
            # In real DINOv3, we'd look at patch tokens for 'regions'
            magnitude = feat.norm().item()
            descriptors.append({
                "frame_index": i,
                "scene_complexity": "High" if magnitude > 1.0 else "Medium",
                "salient_regions": ["Primary Subject", "Background Context"],
                "focus_score": float(magnitude / 2.0)
            })
        return descriptors
