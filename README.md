# disappear_from_webcam
Very useful for meetings in teams when you want to ligthen up everyone's mood

## How to use
First run train_csc.py to choose the sign with which you will disappear. To record the sign press (and hold) 'r'. When enough data is generater - press t.
Then you can run main.py and everything should work

P.S. Later will be added connection to Microsoft Teams feature

## To download models:
curl -L -o deeplab_v3.tflite https://storage.googleapis.com/mediapipe-models/image_segmenter/deeplab_v3/float32/1/deeplab_v3.tflite
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task