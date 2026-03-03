import sys
import os
from multimedia_guard import analyze, Pipeline

def main():
    if len(sys.argv) < 2:
        print("Usage: python smoke_test.py <video_path>")
        return

    video_path = sys.argv[1]
    
    # 1. THE ONE-LINER API
    print(f"\n--- [1] ONE-LINER ANALYSIS: {os.path.basename(video_path)} ---")
    try:
        report = analyze(video_path)
        print(f"Verdict:   {report.overall_label}")
        print(f"Confidence: {report.overall_score:.4f}")
        print(f"Rationale:  {report.explanation}")
        
        # Save One-liner report
        report.save_html("quick_report.html")
        print(f"HTML Report: {os.path.abspath('quick_report.html')}")
    except Exception as e:
        print(f"One-liner failed: {e}")

    # 2. THE ADVANCED PIPELINE API
    print(f"\n--- [2] ADVANCED PIPELINE CONTROL ---")
    try:
        pipe = Pipeline(
            vision_backbone="dinov3_large", 
            authenticity_head="ivyfake_v2",
            fusion_mode="late"
        )
        
        # Predict call (as envisioned by user)
        # Note: In our current implementation, we use predict(path) for uniformity
        full_report = pipe.predict(video_path)
        
        print(f"Verdict:   {full_report.overall_label}")
        print(f"Score:     {full_report.overall_score:.4f}")
        
        print("\nMultimodal Breakdown:")
        for mod, res in full_report.modality_results.items():
            label = res.label if hasattr(res, 'label') else res.get('label', 'UNKNOWN')
            score = res.score if hasattr(res, 'score') else res.get('score', 0.5)
            print(f"  - {mod.upper():<10}: {label:<8} (Score: {score:.3f})")

        print("\nSemantic Insights (from DINOv3):")
        # Metadata is a dict according to Report dataclass
        for insight in full_report.metadata.get("semantic_descriptors", [])[:3]:
            print(f"  - Frame {insight['frame_index']}: {insight['scene_complexity']} complexity, Regions: {insight['salient_regions']}")

        # Save advanced report
        full_report.save_html("advanced_report.html")
        print(f"\nFinal Authenticity & Insight Engine Report saved to: {os.path.abspath('advanced_report.html')}")

    except Exception as e:
        print(f"Advanced Pipeline failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
