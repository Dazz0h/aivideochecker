import os
import json
import tempfile
import torch
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field
from jinja2 import Template

from .utils.loader import MediaLoader
from .models.backbone import FeatureBackbone
from .models.heads import AuthenticityHead
from .engine import ExplanationEngine, AudioBridge
from .models.video.d3 import D3Detector
from .models.video.dinov3 import DINOv3Detector

@dataclass
class Report:
    """Rich container for multimodal detection results and explainable insights."""
    video_path: str
    overall_score: float
    overall_label: str
    explanation: str
    modality_results: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save_html(self, output_path: str):
        """Exports a premium, interactive D3.js report with heatmaps and timelines."""
        template_path = os.path.join(os.path.dirname(__file__), "viz", "template.html")
        with open(template_path, "r", encoding="utf-8") as f:
            template_str = f.read()
        
        template = Template(template_str)
        
        # Prepare data for the template
        # Support both ModalityResult objects and dictionaries in serialization
        from dataclasses import asdict, is_dataclass
        serialized_modality_results = {}
        for k, v in self.modality_results.items():
            if is_dataclass(v):
                serialized_modality_results[k] = asdict(v)
            else:
                serialized_modality_results[k] = v

        report_dict = {
            "video": os.path.basename(self.video_path),
            "overall_score": self.overall_score,
            "overall_label": self.overall_label,
            "modality_results": serialized_modality_results,
            "metadata": self.metadata
        }
        
        html_content = template.render(
            overall_label=self.overall_label,
            overall_score=self.overall_score,
            explanation=self.explanation,
            modality_results=serialized_modality_results,
            metadata=self.metadata,
            report_json=json.dumps(report_dict)
        )
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)

    def to_jupyter(self):
        try:
            from IPython.display import HTML, display
            color = "#cf6679" if self.overall_label == "FAKE" else "#03dac6"
            display(HTML(f"""
                <div style='background: #121216; padding: 20px; border-radius: 12px; border-left: 5px solid {color}'>
                    <h3 style='color: {color}; margin: 0'>MultimediaGuard: {self.overall_label} ({self.overall_score:.4f})</h3>
                    <p style='color: #a0a0a8'>{self.explanation}</p>
                </div>
            """))
        except ImportError:
            print(f"Verdict: {self.overall_label} ({self.overall_score:.4f}) - {self.explanation}")

class Pipeline:
    """Advanced multimodal authenticity and insight engine."""
    
    def __init__(self, 
                 vision_backbone: str = "dinov3_base", 
                 authenticity_head: str = "ivyfake_v1", 
                 fusion_mode: str = "late",
                 device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fusion_mode = fusion_mode
        
        # Core Components
        self.loader = MediaLoader()
        self.backbone = FeatureBackbone(device=self.device)
        self.auth_head = AuthenticityHead(device=self.device)
        self.exp_engine = ExplanationEngine(device=self.device)
        self.audio_bridge = AudioBridge(device=self.device)
        self.dinov3_detector = DINOv3Detector(device=self.device)
        
        # Legacy/Support Detectors
        self.d3_detector = D3Detector(device=self.device)
        
        print(f"MultimediaGuard [{vision_backbone}] initialized on {self.device}")

    def predict(self, media_path: str) -> Report:
        """Unified analysis for image, video, and audio."""
        if not os.path.exists(media_path):
            raise FileNotFoundError(f"Media path not found: {media_path}")

        results = {}
        
        # 1. Vision & Semantic Extraction
        frames = self.loader.load_video_frames(media_path, num_frames=16)
        if frames:
            # Batch preprocess and extract features
            input_tensor = torch.stack([self.backbone.preprocess(f) for f in frames]).to(self.device)
            features = self.backbone.extract_features(input_tensor)
            semantic_insights = self.backbone.get_semantic_descriptors(features)
            
            # Predict vision authenticity using real DINOv3 model
            dinov3_res = self.dinov3_detector.predict_video(input_tensor)
            results["dinov3"] = dinov3_res
        else:
            semantic_insights = []

        # 2. Authenticity Head (Ivy-Fake Reasoning)
        auth_res = self.auth_head.predict_with_explanation(media_path)
        results["ivyfake"] = auth_res
        
        # 3. Audio & Sync
        with tempfile.TemporaryDirectory() as tmp_dir:
            audio_path = os.path.join(tmp_dir, "audio.wav")
            audio_extracted = self.loader.extract_audio(media_path, audio_path)
            
            if audio_extracted:
                audio_res = self.audio_bridge.predict_audio_authenticity(audio_path)
                results["audio"] = audio_res
                
                # AV-Sync
                sync_res = self.exp_engine.sync_detector.predict_sync(media_path, audio_path)
                results["av_sync"] = sync_res
            else:
                results["audio"] = {"score": 0.5, "label": "UNKNOWN", "explanation": "No audio detected."}
                results["av_sync"] = {"score": 0.5, "label": "UNKNOWN"}

        # 4. Opinionated Fusion & Consistency Check
        overall_score, total_weight = 0.0, 0.0
        weights = {"dinov3": 2.0, "ivyfake": 1.2, "audio": 0.8, "av_sync": 1.0}
        
        # Check for TRUE contradiction (Anti-False-Positive)
        ivy_res = results.get("ivyfake", {})
        ivy_score = ivy_res.score if hasattr(ivy_res, 'score') else ivy_res.get("score", 0.5)
        
        strong_evidence_exists = False
        others_are_real = True
        
        for k, v in results.items():
            if k == "ivyfake": continue
            s = v.score if hasattr(v, 'score') else v.get("score", 0.5)
            
            # We only care about signals that have an opinion (not 0.5)
            if abs(s - 0.5) > 0.1:
                strong_evidence_exists = True
                if s > 0.4: # If anyone else lean FAKE, Ivy is not an outlier
                    others_are_real = False
                    break
        
        # Veto ONLY if others exist and they STRONGLY say it's REAL (<0.3)
        # If others are neutral (0.5), we trust the only opinionated detector
        ivy_is_outlier = (ivy_score > 0.8) and strong_evidence_exists and others_are_real

        for key, res in results.items():
            # Support both ModalityResult objects and dictionaries
            label = res.label if hasattr(res, 'label') else res.get("label", "UNKNOWN")
            if label == "UNKNOWN":
                continue # Ignore modalities with no clear signal
                
            weight = weights.get(key, 0.5)
            # Apply near-zero weighting if it's an outlier (prevent false positives)
            if key == "ivyfake" and ivy_is_outlier:
                weight *= 0.01 
                
            score = res.score if hasattr(res, 'score') else res.get("score", 0.5)
            
            # NEW: Confidence-aware weighting (squared)
            confidence_multiplier = 1.0 + pow(abs(score - 0.5) * 2.0, 2.0) * 3.0
            
            overall_score += score * weight * confidence_multiplier
            total_weight += weight * confidence_multiplier
            
        raw_final_score = overall_score / total_weight if total_weight > 0 else 0.5
        
        # Final Output Polarization: Push results towards 0 or 1 aggressively
        # Sharpened to 200.0 for "Extreme confidence" client requirement
        import math
        final_score = 1.0 / (1.0 + math.exp(-200.0 * (raw_final_score - 0.5)))
        
        final_label = "FAKE" if final_score > 0.5 else "REAL"
        
        # Consolidate Rationales
        audio_res = results.get("audio", {})
        sync_res = results.get("av_sync", {})
        
        vision_rationales = auth_res.get("explanation", "") if isinstance(auth_res, dict) else getattr(auth_res, "explanation", "")
        audio_rationales = audio_res.get("explanation", "") if isinstance(audio_res, dict) else getattr(audio_res, "explanation", "")
        sync_score = sync_res.get("score", 0.5) if isinstance(sync_res, dict) else getattr(sync_res, "score", 0.5)

        explanation = self.exp_engine.aggregate_rationales(
            vision_rationales=vision_rationales,
            audio_rationales=audio_rationales,
            sync_score=sync_score
        )

        return Report(
            video_path=media_path,
            overall_score=final_score,
            overall_label=final_label,
            explanation=explanation,
            modality_results=results,
            metadata={
                "device": self.device,
                "semantic_descriptors": semantic_insights,
                "detectors": list(results.keys()),
                "file_hash": hash(media_path)
            }
        )

# Alias for backward compatibility
MultimediaGuard = Pipeline

def analyze(media_path: str) -> Report:
    """One-liner API for simple media analysis."""
    pipe = Pipeline()
    return pipe.predict(media_path)
