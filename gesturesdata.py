import cv2
import mediapipe as mp
import numpy as np
import os
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Camera not found or cannot be opened.")
    exit()

imgSize = 300

# Gesture folders
gestures = {
    "1": "Data/Hello",
    "2": "Data/ThankYou",
    "3": "Data/Please",
    "4":"Data/Want",
    "5":"Data/Bye",
    "6":"Data/What",

}

# Create folders if they don’t exist
for folder in gestures.values():
    os.makedirs(folder, exist_ok=True)

counter = 0

def save_image(folder_path, img_white):
    global counter
    timestamp = int(time.time() * 1000)
    filename = f"{folder_path}/Image_{timestamp}.jpg"
    cv2.imwrite(filename, img_white)
    counter += 1
    print(f"✅ Saved: {filename} (Total: {counter})")

print("📸 Press '1' or '2' to save image, 'q' to quit.")

while True:
    success, img = cap.read()
    if not success:
        print("⚠️ Frame not captured. Exiting...")
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    img_white = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, _ = img.shape
            x_list = [int(lm.x * w) for lm in hand_landmarks.landmark]
            y_list = [int(lm.y * h) for lm in hand_landmarks.landmark]
            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)

            offset = 20
            x_min = max(x_min - offset, 0)
            y_min = max(y_min - offset, 0)
            x_max = min(x_max + offset, w)
            y_max = min(y_max + offset, h)

            img_crop = img[y_min:y_max, x_min:x_max]

            # Skip if crop is empty
            if img_crop.size == 0:
                print("⚠️ Skipped empty crop.")
                continue

            img_white = np.ones((imgSize, imgSize, 3), np.uint8) * 255
            crop_h, crop_w = img_crop.shape[:2]
            aspect_ratio = crop_h / crop_w

            # Resize and center on white background
            if aspect_ratio > 1:
                new_h = imgSize
                new_w = int(crop_w * imgSize / crop_h)
                img_resize = cv2.resize(img_crop, (new_w, new_h))
                x_start = (imgSize - new_w) // 2
                img_white[:, x_start:x_start + new_w] = img_resize
            else:
                new_w = imgSize
                new_h = int(crop_h * imgSize / crop_w)
                img_resize = cv2.resize(img_crop, (new_w, new_h))
                y_start = (imgSize - new_h) // 2
                img_white[y_start:y_start + new_h, :] = img_resize

            cv2.imshow("Cropped", img_crop)
            cv2.imshow("White Background", img_white)

    cv2.imshow("Frame", img)
    key = cv2.waitKey(1) & 0xFF

    # Save image when key pressed
    if key == ord('b'):
        if img_white is not None:
            save_image(gestures["1"], img_white)
        else:
            print("❌ No hand detected, cannot save.")
    elif key == ord('a'):
        if img_white is not None:
            save_image(gestures["2"], img_white)
        else:
            print("❌ No hand detected, cannot save.")

    elif key == ord('c'):
        if img_white is not None:
            save_image(gestures["3"], img_white)
        else:
            print("❌ No hand detected, cannot save.")



    elif key == ord('d'):
        if img_white is not None:
            save_image(gestures["4"], img_white)
        else:
            print("❌ No hand detected, cannot save.")



    elif key == ord('e'):
        if img_white is not None:
            save_image(gestures["5"], img_white)
        else:
            print("❌ No hand detected, cannot save.")




    elif key == ord('f'):
        if img_white is not None:
            save_image(gestures["6"], img_white)
        else:
            print("❌ No hand detected, cannot save.")
    elif key == ord('q'):
        print("👋 Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
