import cv2
import time
from matplotlib.pyplot import clf
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import hand_classifier

# load camera, models
cap = cv2.VideoCapture(0)

BaseOptions = mp.tasks.BaseOptions
ImageSegmenter = mp.tasks.vision.ImageSegmenter
ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = ImageSegmenterOptions(
    base_options=BaseOptions(model_asset_path="deeplab_v3.tflite"),
    running_mode=VisionRunningMode.VIDEO,
    output_category_mask=False,
    output_confidence_masks=True,
)

GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions

gesture_options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path="gesture_recognizer.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
)

def extract_features(hand_landmarks):
    # convert 21 landmarks to a (21, 3) array
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    
    # center around wrist (landmark 0)
    coords -= coords[0]
    
    # scale normalize
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 0:
        coords /= max_dist
        
    return coords.flatten()

# image processing
with (ImageSegmenter.create_from_options(options) as segmenter,
      GestureRecognizer.create_from_options(gesture_options) as recognizer):
    room = None
    start_time = time.monotonic()

    # process each frame
    while cap.isOpened():
        ret, current_frame = cap.read()
        if not ret:
            break

        # convert to mediapipe image
        rgb_frame = cv2.cvtColor(current_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # segment
        timestamp_ms = int((time.monotonic() - start_time) * 1000)
        result = segmenter.segment_for_video(mp_image, timestamp_ms)

        # load the room without you
        conf_mask = result.confidence_masks[15].numpy_view()
        person_pixels = np.count_nonzero(conf_mask > 0.7)
        person_in_frame = (person_pixels / conf_mask.size) > 0.02
        if not person_in_frame:
            room = current_frame

        # check the hand sign (early room check so we won't have to do the feature extraction if we don't need to)
        gesture_result = recognizer.recognize_for_video(mp_image, timestamp_ms)
        if room is not None and gesture_result.gestures:
            features = extract_features(gesture_result.hand_landmarks[0]).reshape(1, -1)
            custom_sign = hand_classifier.predict(features)[0]
            confidence = np.max(hand_classifier.predict_proba(features))
            
            # disappear :D
            if confidence > 0.8:
                background_mask = np.logical_not(conf_mask > 0.5)
                current_frame[background_mask] = room[background_mask]


        # show the frame and exit
        cv2.imshow('frame', current_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()