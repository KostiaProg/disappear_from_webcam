import numpy as np
import mediapipe as mp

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

def create_hand_landmarker():
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
    )

    return HandLandmarker.create_from_options(options)

def create_image_segmenter():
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

    return ImageSegmenter.create_from_options(options)