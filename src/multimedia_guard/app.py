import streamlit as st
import os
import tempfile
import base64
from multimedia_guard import Pipeline

# Page Config
st.set_page_config(
    page_title="MultimediaGuard Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main { background-color: #0a0a0c; color: #e1e1e6; }
    .stButton>button { width: 100%; border-radius: 12px; height: 3em; background-color: #bb86fc; color: black; font-weight: bold; }
    .stMetric { background-color: #121216; padding: 15px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.1); }
    .verdict-FAKE { color: #cf6679; font-weight: bold; font-size: 2rem; }
    .verdict-REAL { color: #03dac6; font-weight: bold; font-size: 2rem; }
    </style>
    """, unsafe_allow_html=True)

def main():
    st.title("🛡️ MultimediaGuard")
    st.subheader("Universal Multimodal Authenticity Engine")

    with st.sidebar:
        st.header("Settings")
        device = st.selectbox("Device", ["cpu", "cuda"] if "cuda" else ["cpu"])
        backbone = st.selectbox("Backbone", ["dinov3_base", "dinov3_large"])
        st.divider()
        st.info("MultimediaGuard uses 5 SOTA detectors to verify media authenticity through vision, audio, and sync analysis.")

    # File uploader
    uploaded_file = st.file_uploader("Upload Media (Video or Image)", type=["mp4", "mov", "avi", "jpg", "png", "webp"])

    if uploaded_file is not None:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.info(f"Loaded: {uploaded_file.name}")
            if uploaded_file.type.startswith("video"):
                st.video(tmp_path)
            else:
                st.image(tmp_path)

        if st.button("🚀 Analyze Media"):
            with st.spinner("Analyzing multimodal signals..."):
                try:
                    # Initialize Pipeline
                    pipe = Pipeline(device=device, vision_backbone=backbone)
                    report = pipe.predict(tmp_path)
                    
                    # Display Results
                    with col2:
                        color_class = f"verdict-{report.overall_label}"
                        st.markdown(f"### Verdict: <span class='{color_class}'>{report.overall_label}</span>", unsafe_allow_html=True)
                        st.metric("Authenticity Score", f"{report.overall_score:.4f}", delta=None)
                        st.write(f"**Rationale:** {report.explanation}")
                        
                        st.divider()
                        st.write("### Modality Breakdown")
                        for mod, res in report.modality_results.items():
                            score = res.get("score", 0.5)
                            label = res.get("label", "UNKNOWN")
                            st.progress(score, text=f"{mod.upper()}: {label} ({score:.3f})")

                    # Generate and Embed HTML Report
                    st.divider()
                    st.header("📊 Interactive D3.js Report")
                    report_path = os.path.join(tempfile.gettempdir(), "ui_report.html")
                    report.save_html(report_path)
                    
                    with open(report_path, "r", encoding="utf-8") as f:
                        html_content = f.read()
                        
                    st.components.v1.html(html_content, height=800, scrolling=True)
                    
                    # Clean up
                    os.unlink(tmp_path)
                    
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.exception(e)

if __name__ == "__main__":
    main()
