import os
import subprocess
from moviepy.editor import VideoFileClip

video_path = r"c:\Users\lanke\Desktop\emma\6951d4bb256b00151e742532.mp4"
output_path = "debug_audio.wav"

print(f"Checking video: {video_path}")
if not os.path.exists(video_path):
    print("Error: Video file does not exist.")
    exit(1)

try:
    print("Attempting moviepy extraction...")
    video = VideoFileClip(video_path)
    print(f"Video duration: {video.duration}")
    print(f"Audio stream present: {video.audio is not None}")
    
    if video.audio:
        video.audio.write_audiofile(output_path)
        print("Moviepy: Audio extracted successfully.")
    else:
        print("Moviepy: No audio stream found.")
except Exception as e:
    print(f"Moviepy failed: {e}")

try:
    print("\nAttempting ffmpeg fallback...")
    res = subprocess.run([
        "ffmpeg", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", "debug_ffmpeg.wav", "-y"
    ], capture_output=True, text=True)
    if res.returncode == 0:
        print("FFmpeg: Audio extracted successfully.")
    else:
        print(f"FFmpeg failed with return code {res.returncode}")
        print(f"Stderr: {res.stderr}")
except Exception as e:
    print(f"FFmpeg execution failed: {e}")
