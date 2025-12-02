import json
import os
import cv2
import time

# Load dictionary + skip words from JSON
with open("videos.json", "r") as f:
    data = json.load(f)

asl_dict = {k: v for k, v in data.items() if k != "skip_words"}
skip_words = set(data.get("skip_words", []))

def play_video_sequence(video_paths, repeat=2):
    cv2.namedWindow("ASL Video", cv2.WINDOW_NORMAL)

    for path in video_paths:
        if not os.path.exists(path):
            print(f"Missing: {path}")
            continue

        for _ in range(repeat):
            cap = cv2.VideoCapture(path)
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imshow("ASL Video", frame)
                if cv2.waitKey(25) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    return
            cap.release()

    cv2.destroyAllWindows()


sentence = input("Enter text: ").strip().lower()
words = sentence.split()

video_paths = []
for word in words:
    if word in skip_words:
        continue
    if word in asl_dict:
        video_paths.append(asl_dict[word])
    else:
        print(f"No ASL video for: {word}")

if video_paths:
    play_video_sequence(video_paths, repeat=2)
else:
    print("⚠ No valid videos found in sentence")
