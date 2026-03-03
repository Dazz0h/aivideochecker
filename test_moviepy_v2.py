import os
try:
    from moviepy import VideoFileClip
    print("Imported VideoFileClip from moviepy successfully.")
except ImportError:
    try:
        from moviepy.editor import VideoFileClip
        print("Imported VideoFileClip from moviepy.editor successfully.")
    except ImportError as e:
        print(f"Failed to import VideoFileClip: {e}")
        exit(1)

video_path = r"c:\Users\lanke\Desktop\emma\6951d4bb256b00151e742532.mp4"
output_path = "test_audio_v2.wav"

try:
    with VideoFileClip(video_path) as video:
        print(f"Audio: {video.audio}")
        if video.audio:
            video.audio.write_audiofile(output_path)
            print("Audio extraction successful.")
        else:
            print("No audio found in video.")
except Exception as e:
    print(f"Error during extraction: {e}")
