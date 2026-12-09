import cv2
import time
import mediapipe as mp
from sklearn.neighbors import KNeighborsClassifier
import joblib
from helpers import extract_features, create_hand_landmarker

N_NEIGHBORS = 5

# load camera and get frame
cap = cv2.VideoCapture(0)
x, y = [], []
start_time = time.monotonic()

with create_hand_landmarker() as landmarker:
    print("Hold a sign and press 'r' to record samples. Press 't' to train & save.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # convert to mediapipe image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - start_time) * 1000)

        # get hand landmarks
        result = landmarker.detect_for_video(mp_image, ts)
        key = cv2.waitKey(1) & 0xFF

        cv2.imshow('frame', frame)

        if result.hand_landmarks:
            features = extract_features(result.hand_landmarks[0])

            # save sample if 'r' is pressed
            if key == ord('r'):
                label = 'custom_sign'
                x.append(features)
                y.append(label)
                print(f"Saved sample for sign '{label}' (Total: {len(y)})")
            else:
                label = 'default_sign'
                x.append(features)
                y.append(label)

        # save and train model if 't' is pressed
        if key == ord('t') and len(set(y)) >= 2:
            clf = KNeighborsClassifier(n_neighbors=N_NEIGHBORS)
            clf.fit(x, y)
            joblib.dump(clf, "data/custom_sign.pkl")
            print("Model trained and saved to data/custom_sign.pkl")
            break
        elif key == ord('q'):
            break