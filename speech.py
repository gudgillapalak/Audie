import os
import speech_recognition as sr
from moviepy.editor import VideoFileClip, concatenate_videoclips

# === CONFIG ===
VIDEO_DIR = "videos"  # Folder with your sign videos (e.g. "learn.mp4", "book.mp4")

# 🎤 STEP 1: Convert Voice → Text
def recognize_speech():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Speak now...")
        audio = recognizer.listen(source)
    try:
        text = recognizer.recognize_google(audio)
        print(f"🗣 You said: {text}")
        return text.lower()
    except sr.UnknownValueError:
        print("❌ Could not understand audio.")
        return ""
    except sr.RequestError:
        print("⚠ Speech recognition service error.")
        return ""

# 🎬 STEP 2: Instantly Play Combined Sign Videos
def play_sign_sequence(text):
    words = text.lower().split()
    clips = []

    for word in words:
        for ext in [".mp4", ".avi", ".mov"]:
            clip_path = os.path.join(VIDEO_DIR, f"{word}{ext}")
            if os.path.exists(clip_path):
                print(f"🎞 Adding: {word}")
                clips.append(VideoFileClip(clip_path))
                break
        else:
            print(f"⚠ No video found for '{word}'")

    if not clips:
        print("❌ No matching videos found.")
        return

    # ⚡ Fast concatenation without re-rendering
    final = concatenate_videoclips(clips, method="compose")

    print("🎬 Playing combined sign sequence...")
    final.preview(fps=24, audio=False)  # No temp export, plays directly
    print("✅ Done!")

    # Close clips to free memory
    for c in clips:
        c.close()
    final.close()

# 🚀 MAIN
if __name__ == "__main__":
    spoken_text = recognize_speech()
    if spoken_text:
        play_sign_sequence(spoken_text)