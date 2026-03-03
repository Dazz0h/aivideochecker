# MultimediaGuard 🛡️

MultimediaGuard is a plug-and-play Python library for multimodal AI-generated content (AIGC) detection. It combines state-of-the-art vision features, deepfake detection models, and audio-visual sync analysis into a single, explainable pipeline.

## Features
- **One-Liner API**: Analyze media with a single function call.
- **Multimodal**: Combines 5 SOTA detectors (DINOv3, D3, IvyFake, Audio, AV-Sync).
- **Explainable**: Generates interactive D3.js reports with heatmaps and timelines.
- **Jupyter Ready**: Built-in support for interactive analysis in notebooks.

## Installation
```bash
pip install -e .
```

## Quick Start (The One-Liner)
```python
import multimedia_guard

# Analyze and generate an interactive report
result = multimedia_guard.analyze("video.mp4")
result.save_html("report.html")

# Output result
print(f"Verdict: {result.overall_label} (Score: {result.overall_score:.4f})")
```

## Detectors Included
1. **DINOv3 (Spatial)**: Fine-tuned ViT for face-level forgery detection.
2. **D3 (Temporal)**: ICCV 2025 training-free detector for motion anomalies.
3. **IvyFake (AIGC)**: CLIP-based explainable region attribution.
4. **Audio Guard**: Synthetic speech detection using RawNet-style features.
5. **AV-Sync**: Consistency analysis between lip movement and speech.

## License
MIT
