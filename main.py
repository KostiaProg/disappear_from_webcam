import cv2
import time
import math
import joblib
import mediapipe as mp
import numpy as np
import pyvirtualcam
from pyvirtualcam import PixelFormat
from helpers import extract_features, create_hand_landmarker, create_image_segmenter

TIME_TO_DISAPPEAR = 5
TIME_TO_SAVE = 3 # seconds

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 3.0
THICKNESS = 14

# load camera, models
cap = cv2.VideoCapture(0)
csc = joblib.load("data/custom_sign.pkl")

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

# image processing
with (create_image_segmenter() as segmenter,
      create_hand_landmarker() as recognizer,
      pyvirtualcam.Camera(width=w, height=h, fps=fps, fmt=PixelFormat.BGR) as cam):
    got_room = None
    loaded_room = cv2.imread("data/room.jpg")

    i = 0
    start_time = time.monotonic()
    save_trigger_time = None

    # process each frame
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # convert to mediapipe image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # segment
        timestamp_ms = int((time.monotonic() - start_time) * 1000)
        result = segmenter.segment_for_video(mp_image, timestamp_ms)

        # load the room without you
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            save_trigger_time = time.monotonic()
            
        if loaded_room is None and save_trigger_time is not None and (time.monotonic() - save_trigger_time) >= TIME_TO_SAVE:
            conf_mask = result.confidence_masks[15].numpy_view().squeeze()
            person_pixels = np.count_nonzero(conf_mask > 0.7)
            person_in_frame = (person_pixels / conf_mask.size) > 0.02
            if not person_in_frame:
                got_room = frame.copy()

        # choose between saved and current loaded
        if loaded_room is not None:
            room = loaded_room.copy()
        else:
            room = got_room.copy()

        # already disappeared, keep the room
        if i >= TIME_TO_DISAPPEAR:
            show_frame = room
        else:
            # check the hand sign (early room check so we won't have to do the feature extraction if we don't need to)
            gesture_result = recognizer.detect_for_video(mp_image, timestamp_ms)
            if (got_room is not None or loaded_room is not None) and gesture_result.hand_landmarks:
                features = extract_features(gesture_result.hand_landmarks[0]).reshape(1, -1)
                custom_sign = csc.predict(features)[0]
                confidence = np.max(csc.predict_proba(features))
                
                # disappear :D
                if custom_sign == 'custom_sign' and confidence > 0.8:
                    i += 1
                    alpha = i / float(TIME_TO_DISAPPEAR)
                    beta = 1.0 - alpha

                    if loaded_room is not None:
                        room = loaded_room.copy()
                    else:
                        room = got_room.copy()
                    
                    show_frame = cv2.addWeighted(frame, beta, room, alpha, 0.0)
            else:
                if save_trigger_time is not None:
                    remaining = math.ceil(TIME_TO_SAVE - (time.monotonic() - save_trigger_time))

                    if remaining > -1:
                        if remaining > 0:
                            text = str(remaining)
                        else:
                            text = "Saved!"

                        (text_w, text_h), _ = cv2.getTextSize(text, FONT, FONT_SCALE, THICKNESS)
                        x = (w - text_w) // 2
                        y = (h + text_h) // 2

                        cv2.putText(frame, text, (x, y), FONT, FONT_SCALE, (0, 255, 0), THICKNESS)
                    else:
                        save_trigger_time = None

                show_frame = frame


        # show the frame and exit
        cam.send(frame)
        cam.sleep_until_next_frame()
        cv2.imshow('frame', show_frame)

        # exit if 'q' is pressed
        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()