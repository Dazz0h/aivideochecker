import torch
import torch.nn as nn
from typing import Dict, Any, List, Optional
from .video.ivyfake import IvyFakeDetector

class AuthenticityHead(nn.Module):
    """Pre-wired to Ivy-Fake style labels and reasoning."""
    
    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.detector = IvyFakeDetector(device=device)
        self.to(device)

    def predict_with_explanation(self, media_path: str) -> Dict[str, Any]:
        """Provides a prediction along with a natural-language rationale."""
        res = self.detector.predict_video(media_path)
        score = res.get("score", 0.5)
        label = res.get("label", "UNKNOWN")
        details = res.get("details", {})
        
        # Reason generation based on ivyfake metrics
        rationales = []
        if details.get("temporal_sim", 1.0) < 0.8:
            rationales.append("Detected temporal incoherence (jittering or frame-to-frame motion artifacts).")
        if details.get("spatial_anomaly", 0.0) > 0.6:
            rationales.append("Detected spatial inconsistencies (warping or texture anomalies around key regions).")
            
        if not rationales:
            rationales.append("Media appears to be authentic with consistent signals.")
            
        return {
            "score": score,
            "label": label,
            "explanation": " ".join(rationales),
            "details": details
        }
