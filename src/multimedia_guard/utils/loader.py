import cv2
import numpy as np
import os
import requests
from typing import List, Optional, Union, Tuple
from io import BytesIO
from PIL import Image

class MediaLoader:
    """Unified loader for image, video, and audio from paths, URLs, or in-memory arrays."""
    
    @staticmethod
    def load_image(source: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """Loads an image into a RGB numpy array."""
        if isinstance(source, np.ndarray):
            return source
        if isinstance(source, Image.Image):
            return np.array(source.convert("RGB"))
        
        if source.startswith(("http://", "https://")):
            response = requests.get(source)
            source = BytesIO(response.content)
            img = Image.open(source).convert("RGB")
        else:
            img = Image.open(source).convert("RGB")
        
        return np.array(img)

    @staticmethod
    def load_video_frames(source: str, num_frames: int = 16) -> List[np.ndarray]:
        """Extracts N evenly spaced frames from a video file."""
        if source.startswith(("http://", "https://")):
            # Basic implementation: download to temp and read
            response = requests.get(source, stream=True)
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                for chunk in response.iter_content(chunk_size=8192):
                    tmp.write(chunk)
                source = tmp.name

        cap = cv2.VideoCapture(source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return []
            
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        cap.release()
        return frames

    @staticmethod
    def extract_audio(video_path: str, output_path: str) -> bool:
        """Extracts audio from video file using moviepy (supports v1 and v2)."""
        video_path = os.path.abspath(video_path)
        output_path = os.path.abspath(output_path)
        print(f"[Loader] Attempting audio extraction from: {video_path}")
        print(f"[Loader] Target output path: {output_path}")
        print(f"[Loader] Path exists: {os.path.exists(video_path)}")
        try:
            # Try moviepy v2 first
            try:
                from moviepy import VideoFileClip
                print("[Loader] Imported VideoFileClip from moviepy")
            except ImportError:
                from moviepy.editor import VideoFileClip
                print("[Loader] Imported VideoFileClip from moviepy.editor")
            
            with VideoFileClip(video_path) as video:
                print(f"[Loader] Video object created. Audio: {video.audio}")
                if video.audio:
                    print(f"[Loader] Audio duration: {video.audio.duration}")
                    video.audio.write_audiofile(output_path, logger=None)
                    print(f"[Loader] Audio file written: {os.path.exists(output_path)}")
                    return os.path.exists(output_path)
                else:
                    print(f"[Loader] No audio stream found in {os.path.basename(video_path)}")
        except Exception as e:
            print(f"[Loader] Moviepy extraction failed: {e}. Trying fallback...")
            # Fallback to ffmpeg command
            import subprocess
            try:
                res = subprocess.run([
                    "ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", output_path, "-y"
                ], capture_output=True, text=True)
                if res.returncode == 0:
                    print("[Loader] FFmpeg fallback success")
                    return True
                else:
                    print(f"[Loader] FFmpeg fallback failed: {res.stderr}")
            except Exception as fe:
                print(f"[Loader] All audio extraction methods failed. Fallback error: {fe}")
        
        return False
