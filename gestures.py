import copy
import os
import datetime
import math
import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

print("INFO: Initializing System")

# Load Keras model
model = load_model(r"C:\Users\HP\Desktop\newyu\Model\keras_model.h5")
with open(r"C:\Users\HP\Desktop\newyu\Model\labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

# Constants
CAP_DEVICE = 0
CAP_WIDTH = 640
CAP_HEIGHT = 480
OFFSET = 20
IMG_SIZE = 300
DEBUG = int(os.environ.get("DEBUG", "0")) == 1

# FPS calculation
class CvFpsCalc:
    def __init__(self, buffer_len=10):
        self._start_tick = cv2.getTickCount()
        self._buffer_len = buffer_len
        self._fps_buffer = []

    def get(self):
        current_tick = cv2.getTickCount()
        diff = (current_tick - self._start_tick) / cv2.getTickFrequency()
        self._start_tick = current_tick
        fps = 1 / diff if diff > 0 else 0
        self._fps_buffer.append(fps)
        if len(self._fps_buffer) > self._buffer_len:
            self._fps_buffer.pop(0)
        return sum(self._fps_buffer) / len(self._fps_buffer)

cv_fps = CvFpsCalc(buffer_len=10)

# Mediapipe hands setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6)
mp_draw = mp.solutions.drawing_utils

# Capture device
cap = cv2.VideoCapture(CAP_DEVICE)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)

# Load background template
background_image = cv2.imread("resources/audie.png")
if background_image is None:
    background_image = np.ones((720, 1080, 3), np.uint8) * 50  # fallback dark gray

print("INFO: System is up & running")
print("INFO: Press 'q' to quit. Press '9' to take a screenshot.")

# Create folder for screenshots
os.makedirs("ss", exist_ok=True)

while True:
    fps = cv_fps.get()

    key = cv2.waitKey(1)
    if key == 27 or key == ord('q'):  # ESC or 'q'
        print("INFO: Exiting...")
        break
    elif key == 57:  # '9'
        name = datetime.datetime.now().strftime("%m%d%Y-%H%M%S")
        screenshot = background_image.copy()
        cv2.imwrite(f"ss/{name}.png", screenshot)

    success, img = cap.read()
    if not success:
        continue

    img = cv2.resize(img, (CAP_WIDTH, CAP_HEIGHT))
    img = cv2.flip(img, 1)
    debug_image = copy.deepcopy(img)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    result_overlay = np.zeros((127, 299, 3), np.uint8) + 255  # empty overlay for label/result

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = []
            h, w, c = img.shape
            for lm in hand_landmarks.landmark:
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            x_list = [pt[0] for pt in lm_list]
            y_list = [pt[1] for pt in lm_list]
            x_min, x_max = max(min(x_list) - OFFSET, 0), min(max(x_list) + OFFSET, w)
            y_min, y_max = max(min(y_list) - OFFSET, 0), min(max(y_list) + OFFSET, h)

            img_crop = img[y_min:y_max, x_min:x_max]
            if img_crop.size == 0:
                continue

            # Create white background and fit cropped hand into 300x300
            img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255
            crop_h, crop_w = img_crop.shape[:2]
            aspect_ratio = crop_h / crop_w

            try:
                if aspect_ratio > 1:
                    k = IMG_SIZE / crop_h
                    w_cal = math.ceil(k * crop_w)
                    img_resize = cv2.resize(img_crop, (w_cal, IMG_SIZE))
                    w_gap = math.ceil((IMG_SIZE - w_cal) / 2)
                    img_white[:, w_gap:w_gap + w_cal] = img_resize
                else:
                    k = IMG_SIZE / crop_w
                    h_cal = math.ceil(k * crop_h)
                    img_resize = cv2.resize(img_crop, (IMG_SIZE, h_cal))
                    h_gap = math.ceil((IMG_SIZE - h_cal) / 2)
                    img_white[h_gap:h_gap + h_cal, :] = img_resize
            except:
                continue

            img_input = cv2.resize(img_white, (224, 224))
            img_input = img_input.astype(np.float32) / 255.0
            img_input = np.expand_dims(img_input, axis=0)

            prediction = model.predict(img_input, verbose=0)
            index = np.argmax(prediction)
            confidence = prediction[0][index]
            label = f"{labels[index]} ({confidence*100:.1f}%)"

            # Draw prediction overlay
            cv2.rectangle(result_overlay, (0, 0), (299, 127), (255, 0, 255), cv2.FILLED)
            cv2.putText(result_overlay, label, (10, 80),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            cv2.rectangle(debug_image, (x_min, y_min), (x_max, y_max), (255, 0, 255), 3)

            if DEBUG:
                mp_draw.draw_landmarks(debug_image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Overlay video feed, result, and FPS on background
    bg_copy = background_image.copy()
    bg_copy[170:170 + CAP_HEIGHT, 50:50 + CAP_WIDTH] = debug_image
    bg_copy[240:240 + result_overlay.shape[0], 731:731 + result_overlay.shape[1]] = result_overlay

    if DEBUG:
        cv2.putText(bg_copy, f"FPS: {fps:.1f}", (118, 678), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Recognition", bg_copy)

cap.release()
cv2.destroyAllWindows()
print("INFO: Bye")
