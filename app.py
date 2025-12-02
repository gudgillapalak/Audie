from flask import Flask, render_template, Response, jsonify, request, send_from_directory
import time
import copy
import csv
import os
import datetime
import cv2 as cv
import mediapipe as mp
import json
import numpy as np
import math
from tensorflow.keras.models import load_model
from dotenv import load_dotenv
import speech_recognition as sr
from moviepy.editor import VideoFileClip, concatenate_videoclips

# -------------------- Flask App --------------------
app = Flask(__name__)

latest_prediction = {"label": "—", "confidence": 0.0, "time": None}

# ==============================================================
#                     ALPHABET DETECTION
# ==============================================================

from slr.model.classifier import KeyPointClassifier
from slr.utils.args import get_args
from slr.utils.cvfpscalc import CvFpsCalc
from slr.utils.landmarks import draw_landmarks
from slr.utils.draw_debug import (
    get_result_image,
    get_fps_log_image,
    draw_bounding_rect,
    draw_hand_label,
    show_fps_log,
    show_result
)
from slr.utils.pre_process import (
    calc_bounding_rect,
    calc_landmark_list,
    pre_process_landmark
)
from slr.utils.logging import (
    log_keypoints,
    get_dict_form_list,
    get_mode
)


def load_background_image(filename="background.png"):
    """Load background safely, fallback to gray if missing or unreadable."""
    background_path = os.path.join(app.root_path, "resources", filename)
    background_image = cv.imread(background_path)

    if background_image is None:
        print(f"⚠ Could not load {background_path}. Using gray fallback.")
        background_image = np.ones((720, 1080, 3), np.uint8) * 50

    # Ensure minimum size to hold overlays
    min_height, min_width = 720, 1080
    h, w = background_image.shape[:2]
    if h < min_height or w < min_width:
        print(f"⚠ Background too small ({w}x{h}), resizing to {min_width}x{min_height}")
        background_image = cv.resize(background_image, (min_width, min_height))

    return background_image


def detection_frame_generator():
    """Alphabet detection video feed"""
    print("INFO: Initializing Alphabet Detection System")
    load_dotenv()
    args = get_args()

    keypoint_file = "slr/model/keypoint.csv"
    counter_obj = get_dict_form_list(keypoint_file)

    CAP_DEVICE = 0
    CAP_WIDTH = args.width
    CAP_HEIGHT = args.height

    USE_STATIC_IMAGE_MODE = True
    MAX_NUM_HANDS = args.max_num_hands
    MIN_DETECTION_CONFIDENCE = args.min_detection_confidence
    MIN_TRACKING_CONFIDENCE = args.min_tracking_confidence

    USE_BRECT = args.use_brect
    MODE = args.mode
    DEBUG = int(os.environ.get("DEBUG", "0")) == 1

    cap = cv.VideoCapture(CAP_DEVICE)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, CAP_WIDTH)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)

    # ✅ Load safe background (try background.png, fallback to gray)
    background_image = load_background_image("background.png")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=USE_STATIC_IMAGE_MODE,
        max_num_hands=MAX_NUM_HANDS,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE
    )

    keypoint_classifier = KeyPointClassifier()

    keypoint_labels_file = "slr/model/label.csv"
    with open(keypoint_labels_file, encoding="utf-8-sig") as f:
        key_points = csv.reader(f)
        keypoint_classifier_labels = [row[0] for row in key_points]

    cv_fps = CvFpsCalc(buffer_len=10)
    print("INFO: Alphabet System is up & running")

    while True:
        fps = cv_fps.get()
        success, image = cap.read()
        if not success:
            continue

        image = cv.resize(image, (CAP_WIDTH, CAP_HEIGHT))
        image = cv.flip(image, 1)
        debug_image = copy.deepcopy(image)
        result_image = get_result_image()
        fps_log_image = get_fps_log_image()

        image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if DEBUG:
            MODE = get_mode(0, MODE)
            fps_log_image = show_fps_log(fps_log_image, fps)

        hand_sign_text = ""

        if results.multi_hand_landmarks is not None:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                use_brect = True
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                pre_processed_landmark_list = pre_process_landmark(landmark_list)

                if MODE == 0:
                    hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
                    if hand_sign_id == 25:
                        hand_sign_text = ""
                    else:
                        hand_sign_text = keypoint_classifier_labels[hand_sign_id]
                    result_image = show_result(result_image, handedness, hand_sign_text)
                elif MODE == 1:
                    log_keypoints(0, pre_processed_landmark_list, counter_obj, data_limit=1000)

                debug_image = draw_bounding_rect(debug_image, use_brect, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_hand_label(debug_image, brect, handedness)

        # ✅ Safe composition
        try:
            background = background_image.copy()
            background[170:170 + 480, 50:50 + 640] = debug_image
            background[240:240 + 127, 731:731 + 299] = result_image
            background[678:678 + 30, 118:118 + 640] = fps_log_image
            display_frame = background
        except Exception as e:
            print(f"⚠ Composition error: {e}")
            display_frame = debug_image

        latest_prediction["label"] = hand_sign_text if hand_sign_text else "—"
        latest_prediction["time"] = datetime.datetime.now().strftime("%H:%M:%S")

        ret, buffer = cv.imencode(".jpg", display_frame)
        if not ret:
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


# ==============================================================
#                     GESTURE DETECTION
# ==============================================================

print("INFO: Initializing Gesture Detection System")
model = load_model(r"D:\ACM\test\Model\keras_model.h5")
with open(r"D:\ACM\test\Model\labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]


def gesture_frame_generator():
    """Gesture detection video feed (no background UI image)"""
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6)
    mp_draw = mp.solutions.drawing_utils

    CAP_DEVICE = 0
    CAP_WIDTH, CAP_HEIGHT = 640, 480
    OFFSET, IMG_SIZE = 20, 300

    cap = cv.VideoCapture(CAP_DEVICE)

    print("INFO: Gesture System is up & running (no UI image)")

    while True:
        success, img = cap.read()
        if not success:
            continue

        img = cv.resize(img, (CAP_WIDTH, CAP_HEIGHT))
        img = cv.flip(img, 1)
        debug_image = copy.deepcopy(img)
        img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        label, confidence = "—", 0.0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                lm_list = [(int(lm.x * CAP_WIDTH), int(lm.y * CAP_HEIGHT)) for lm in hand_landmarks.landmark]
                x_list, y_list = zip(*lm_list)
                x_min, x_max = max(min(x_list) - OFFSET, 0), min(max(x_list) + OFFSET, CAP_WIDTH)
                y_min, y_max = max(min(y_list) - OFFSET, 0), min(max(y_list) + OFFSET, CAP_HEIGHT)
                img_crop = img[y_min:y_max, x_min:x_max]
                if img_crop.size == 0:
                    continue

                img_white = np.ones((IMG_SIZE, IMG_SIZE, 3), np.uint8) * 255
                crop_h, crop_w = img_crop.shape[:2]
                aspect_ratio = crop_h / crop_w
                try:
                    if aspect_ratio > 1:
                        k = IMG_SIZE / crop_h
                        w_cal = math.ceil(k * crop_w)
                        img_resize = cv.resize(img_crop, (w_cal, IMG_SIZE))
                        w_gap = math.ceil((IMG_SIZE - w_cal) / 2)
                        img_white[:, w_gap:w_gap + w_cal] = img_resize
                    else:
                        k = IMG_SIZE / crop_w
                        h_cal = math.ceil(k * crop_h)
                        img_resize = cv.resize(img_crop, (IMG_SIZE, h_cal))
                        h_gap = math.ceil((IMG_SIZE - h_cal) / 2)
                        img_white[h_gap:h_gap + h_cal, :] = img_resize
                except:
                    continue

                img_input = cv.resize(img_white, (224, 224)).astype(np.float32) / 255.0
                img_input = np.expand_dims(img_input, axis=0)
                prediction = model.predict(img_input, verbose=0)
                index = np.argmax(prediction)
                confidence = prediction[0][index]
                label = f"{labels[index]}"

                # Draw gesture result directly on the webcam feed
                cv.putText(debug_image, f"{label} ({confidence*100:.1f}%)", (20, 50),
                           cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                cv.rectangle(debug_image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        latest_prediction["label"] = label
        latest_prediction["confidence"] = float(confidence)
        latest_prediction["time"] = datetime.datetime.now().strftime("%H:%M:%S")

        ret, buffer = cv.imencode('.jpg', debug_image)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    cap.release()


# ==============================================================
#                     TEXT → VIDEO, SPEECH → VIDEO, ROUTES
# ==============================================================

@app.route('/textvideo')
def textvideo_page():
    return render_template('textvideo.html')


@app.route('/generate_video', methods=['POST'])
def generate_video():
    data = request.get_json()
    sentence = data.get("sentence", "").strip().lower()
    if not sentence:
        return jsonify({"error": "Empty input"}), 400

    video_dir = "videos"
    words = sentence.split()
    video_paths = []

    for word in words:
        for ext in [".mp4", ".avi", ".mov"]:
            path = os.path.join(video_dir, f"{word}{ext}")
            if os.path.exists(path):
                video_paths.append(f"/videos/{word}{ext}")
                break

    if not video_paths:
        return jsonify({"error": "No valid videos found"}), 404

    return jsonify({"videos": video_paths})


@app.route('/speech_to_video', methods=['GET'])
def speech_to_video():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("🎤 Speak now...")
        audio = recognizer.listen(source)

    try:
        text = recognizer.recognize_google(audio)
        print(f"🗣 You said: {text}")
        sentence = text.lower()
    except sr.UnknownValueError:
        return jsonify({"error": "Could not understand audio"}), 400
    except sr.RequestError:
        return jsonify({"error": "Speech recognition service error"}), 500

    video_dir = "videos"
    words = sentence.split()
    video_paths = []

    for word in words:
        for ext in [".mp4", ".avi", ".mov"]:
            path = os.path.join(video_dir, f"{word}{ext}")
            if os.path.exists(path):
                video_paths.append(f"/videos/{word}{ext}")
                break

    if not video_paths:
        return jsonify({"error": "No valid videos found for spoken input"}), 404

    return jsonify({"videos": video_paths, "text": sentence})


@app.route('/videos/<path:filename>')
def serve_video(filename):
    return send_from_directory('videos', filename)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(detection_frame_generator(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/gesture')
def gesture_page():
    return render_template('gestures.html')


@app.route('/gesture_feed')
def gesture_feed():
    return Response(gesture_frame_generator(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/prediction')
def prediction():
    return jsonify(latest_prediction)


# ==============================================================
#                     MAIN ENTRY
# ==============================================================

if __name__ == '__main__':
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
