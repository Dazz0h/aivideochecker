import os
import torch
from typing import Dict, Any, List, Optional
from .models.video.av_sync import AVSyncDetector
from .models.audio.detector import AudioDetector

class ExplanationEngine:
    """Aligns regions with rationales and aggregates across frames."""
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.sync_detector = AVSyncDetector(device=device)

    def aggregate_rationales(self, 
                             vision_rationales: str, 
                             audio_rationales: str, 
                             sync_score: float) -> str:
        """Combines multimodal rationales into a single natural-language explanation."""
        rationales = [vision_rationales]
        if audio_rationales:
            rationales.append(audio_rationales)
        
        if sync_score < 0.3:
            rationales.append("Significant lip-sync mismatch detected, common in deepfake synthesis.")
            
        return " ".join(rationales)

class AudioBridge:
    """Basic audio encoder for fusing speech/background cues with visual signals."""
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self.audio_detector = AudioDetector(device=device)

    def predict_audio_authenticity(self, audio_path: str) -> Dict[str, Any]:
        """Provides audio authenticity results."""
        if not os.path.exists(audio_path):
            return {"score": 0.5, "label": "UNKNOWN", "explanation": "No audio signal detected."}
            
        res = self.audio_detector.predict_audio(audio_path)
        score = res.score
        
        explanation = "Speech appears authentic." if score < 0.5 else "Speech shows synthetic speech markers (RawNet profile)."
        return {
            "score": score,
            "label": "FAKE" if score > 0.5 else "REAL",
            "explanation": explanation,
            "details": res.details
        }
