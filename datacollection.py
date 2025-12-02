import cv2
import mediapipe as mp
import numpy as np
import time
import os

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
imgSize = 300  # White image size

folder = "Data/A"
folder1 = "Data/B"
folder2 = "Data/C"
folder3 = "Data/D"
folder4 = "Data/E"
folder5 = "Data/F"
folder6 = "Data/G"
folder7 = "Data/H"
folder8 = "Data/I"
folder9 = "Data/J"
folder10 = "Data/K"
folder11 = "Data/L"
folder12 = "Data/M"
folder13 = "Data/N"
folder14 = "Data/O"
folder15 = "Data/P"
folder16 = "Data/Q"
folder17 = "Data/R"
folder18 = "Data/S"
folder19 = "Data/T"
folder20 = "Data/U"
folder21 = "Data/V"
folder22 = "Data/W"
folder23 = "Data/X"
folder24 = "Data/Y"
folder25 = "Data/Z"



os.makedirs(folder, exist_ok=True)  # Make folder if not exists
counter = 0

while True:
    success, img = cap.read()
    if not success:
        break

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    img_white = None  # Initialize for scope
    img_crop = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h_img, w_img, _ = img.shape
            x_list = []
            y_list = []

            for lm in hand_landmarks.landmark:
                x_list.append(int(lm.x * w_img))
                y_list.append(int(lm.y * h_img))

            x_min, x_max = min(x_list), max(x_list)
            y_min, y_max = min(y_list), max(y_list)

            offset = 20
            x_min = max(x_min - offset, 0)
            y_min = max(y_min - offset, 0)
            x_max = min(x_max + offset, w_img)
            y_max = min(y_max + offset, h_img)

            img_crop = img[y_min:y_max, x_min:x_max]
            img_white = np.ones((imgSize, imgSize, 3), np.uint8) * 255

            crop_h, crop_w = img_crop.shape[:2]
            aspect_ratio = crop_h / crop_w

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

            cv2.imshow("Imagecrop", img_crop)
            cv2.imshow("Imagewhite", img_white)

    cv2.imshow("frame", img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('a') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('b') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder1}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('c') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder2}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('d') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder3}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('e') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder4}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('f') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder5}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('g') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder6}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('h') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder7}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('i') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder8}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('j') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder9}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('k') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder10}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('l') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder11}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('m') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder12}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('n') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder13}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('o') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder14}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('p') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder15}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('q') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder16}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('r') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder17}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('s') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder18}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('t') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder19}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('u') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder20}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('v') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder21}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('w') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder22}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('x') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder23}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")

    if key == ord('y') and img_white is not None:
        timestamp = time.time()
        filename = f"{folder23}/Image_{int(timestamp)}.jpg"
        cv2.imwrite(filename, img_white)
        counter += 1
        print(f"Saved: {filename} (Total: {counter})")


    elif key == ord('.'):
        break

cap.release()
cv2.destroyAllWindows()
