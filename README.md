# disappear_from_webcam
Very useful for meetings in teams when you want to ligthen up everyone's mood

## How to use
First run train_csc.py to choose the sign with which you will disappear. To record the sign press (and hold) 'r'. When enough data is generater - press t.
Then you can run main.py and you have 2 choices: you can either load presaved image in data/room.jpg, or you can get room by pressing 's', exiting the webcam area, and after TIME_TO_SAVE second the room will be saved in variable.
#### If you did everything correctly, everything will work with your hand gesture :D

### Constants:

N_NEIGHBORS - level of complexity for KNN model
TIME_TO_DISAPPEAR - how fast disappear from the screen
TIME_TO_SAVE - after this amount of second the picture of empty room will be saved
FONT, FONT_SCALE, THICKNESS - parameters of displayed text during "room screenshot"

P.S. Later will be added connection to Microsoft Teams feature

## To download models:
curl -L -o deeplab_v3.tflite https://storage.googleapis.com/mediapipe-models/image_segmenter/deeplab_v3/float32/1/deeplab_v3.tflite
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
