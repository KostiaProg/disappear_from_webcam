import cv2
import time
import math
import joblib
import mediapipe as mp
import numpy as np
from helpers import extract_features, create_hand_landmarker, create_image_segmenter

TIME_TO_DISAPPEAR = 10
TIME_TO_SAVE = 3 # seconds

# load camera, models
cap = cv2.VideoCapture(0)
csc = joblib.load("data/custom_sign.pkl")

# image processing
with (create_image_segmenter() as segmenter, create_hand_landmarker() as recognizer):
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
                save_trigger_time = None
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
                    remaining = int(TIME_TO_SAVE - (time.monotonic() - save_trigger_time))

                    if remaining > 0:
                        text = str(math.ceil(remaining))
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 3.0
                        thickness = 14

                        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
                        h, w, _ = frame.shape
                        x = (w - text_w) // 2
                        y = (h + text_h) // 2

                        cv2.putText(frame, text, (x, y), font, font_scale, (0, 0, 255), thickness)

                show_frame = frame


        # show the frame and exit
        cv2.imshow('frame', show_frame)
        if key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()