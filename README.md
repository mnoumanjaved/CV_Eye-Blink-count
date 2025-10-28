# Computer Vision Projects - Face Detection & Eye Blink Counter

Two beginner-friendly computer vision projects using Python and OpenCV!

## Projects Included

### 1. Face Detection (face_detection.py)
Uses Deep Neural Networks (DNN) to detect faces at ANY angle in real-time. Detects tilted, sideways, and partial faces with confidence scores!

### 2. Eye Blink Counter (eye_blink_counter.py)
Detects and counts eye blinks in real-time using facial landmarks and Eye Aspect Ratio (EAR) algorithm. Perfect for learning advanced CV concepts!

## What You'll Learn

- Working with webcams and video streams
- Image processing with OpenCV
- Face detection using DNN (Deep Neural Networks)
- Facial landmark detection with dlib
- Eye Aspect Ratio (EAR) calculation
- Real-time event detection (blinks)

## Requirements

- Python 3.7 or higher
- A working webcam
- Internet connection (for initial setup)

## Installation Steps

### Step 1: Install Python
If you don't have Python installed, download it from [python.org](https://www.python.org/downloads/)

### Step 2: Install Required Libraries
Open your terminal/command prompt in this folder and run:

```bash
pip install -r requirements.txt
```

This will install:
- **opencv-python**: The main library for computer vision tasks
- **numpy**: Used for numerical operations
- **dlib**: Facial landmark detection library
- **scipy**: Scientific computing (for distance calculations)
- **imutils**: Convenience functions for OpenCV

**Note**: Installing dlib may take 5-10 minutes as it needs to compile from source.

## How to Run the Projects

### Project 1: Face Detection

```bash
python face_detection.py
```

**First time**: Downloads AI model files (~10MB) automatically.

**What to expect**:
- Green rectangles around detected faces
- Confidence percentage above each face
- Works with tilted/sideways faces

**Controls**: Press **'q'** to quit

---

### Project 2: Eye Blink Counter

```bash
python eye_blink_counter.py
```

**First time**: Downloads facial landmarks model (~65MB) automatically.

**What to expect**:
- Green outlines around your eyes
- Real-time blink counting
- "BLINKING" text when eyes close
- EAR (Eye Aspect Ratio) value displayed

**Controls**:
- Press **'q'** to quit
- Press **'r'** to reset counter

## Understanding the Code

### Face Detection (DNN-based)

Uses a **Deep Neural Network (DNN)** with ResNet-10 architecture:
1. Pre-trained on large datasets for robust face detection
2. Works with faces at any angle, even partial views
3. Returns confidence scores for each detection

**Key Components**:
- **cv2.dnn.readNetFromCaffe()**: Loads the DNN model
- **cv2.dnn.blobFromImage()**: Preprocesses frames for the neural network
- **net.forward()**: Runs inference to detect faces

### Eye Blink Counter (Landmark-based)

Uses **Eye Aspect Ratio (EAR)** algorithm:
1. Detects 68 facial landmarks on the face
2. Tracks 6 points around each eye
3. Calculates EAR = (vertical distances) / (2 * horizontal distance)
4. When EAR drops below threshold (0.25), eye is considered closed
5. Counts blinks when eyes close then reopen

**Key Components**:
- **dlib.get_frontal_face_detector()**: Detects faces
- **dlib.shape_predictor()**: Predicts 68 facial landmarks
- **eye_aspect_ratio()**: Custom function calculating EAR
- **scipy.spatial.distance.euclidean()**: Calculates distances between points

## Troubleshooting

### General Issues

**Problem: "Could not access the webcam"**
- Make sure your webcam is connected and not being used by another application
- Try changing `0` to `1` in the line `video_capture = cv2.VideoCapture(0)`
- On Windows, allow camera access in Privacy Settings

**Problem: dlib installation fails**
- Install Visual Studio Build Tools (Windows) or build-essential (Linux)
- Or try: `pip install cmake` first, then retry
- Alternative: `conda install -c conda-forge dlib` (if using Anaconda)

### Face Detection Issues

**Problem: Model files won't download**
- Check your internet connection
- Models download automatically on first run
- Files saved in project directory

**Problem: Low detection accuracy**
- Ensure good lighting
- Adjust `confidence_threshold` in code (default: 0.5)

### Eye Blink Counter Issues

**Problem: No blinks detected**
- Make sure your full face is visible
- Adjust `EAR_THRESHOLD` (default: 0.25, try 0.2-0.3)
- Good lighting is essential
- Try blinking slowly and deliberately at first

**Problem: Too many false blinks**
- Increase `EAR_THRESHOLD` to 0.27 or 0.28
- Increase `CONSECUTIVE_FRAMES` to 4 or 5

**Problem: "Could not load shape predictor"**
- The model downloads automatically on first run
- Ensure you have ~70MB free disk space
- Check internet connection

## Next Steps to Learn More

### Beginner Level
1. Modify the blink counter to also count left/right eye blinks separately
2. Add a timer to calculate blinks per minute
3. Save detection screenshots to files
4. Change colors and text sizes

### Intermediate Level
1. Detect yawns using mouth aspect ratio (MAR)
2. Add head pose estimation
3. Create a drowsiness detection system (for drivers)
4. Implement smile detection
5. Track eye gaze direction

### Advanced Level
1. Add face recognition to identify specific people
2. Implement emotion detection
3. Create a fatigue monitoring system
4. Add age and gender estimation
5. Build a real-time attention tracking system

## Additional Resources

### Documentation
- [OpenCV Documentation](https://docs.opencv.org/)
- [OpenCV DNN Face Detection](https://docs.opencv.org/4.x/d2/d58/tutorial_table_of_content_dnn.html)
- [dlib Facial Landmarks](http://dlib.net/face_landmark_detection.py.html)
- [Python OpenCV Tutorial](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)

### Research Papers
- [Eye Aspect Ratio for Blink Detection](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)
- [Facial Landmark Detection](http://dlib.net/files/papers/facial_landmarks_cvpr2014.pdf)

### Video Tutorials
- Search YouTube for: "OpenCV Eye Blink Detection"
- Search YouTube for: "dlib Facial Landmarks Tutorial"

## Project Structure

```
cv_1/
├── face_detection.py           # DNN-based face detection
├── eye_blink_counter.py        # Eye blink detection & counting
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── deploy.prototxt            # DNN config (auto-downloaded)
├── res10_300x300_ssd_iter_140000.caffemodel  # DNN model (auto-downloaded)
└── shape_predictor_68_face_landmarks.dat     # Landmarks model (auto-downloaded)
```

## License

Free to use for learning purposes!

## Credits

Created for learning computer vision concepts. Uses pre-trained models from:
- OpenCV DNN face detector
- dlib 68-point facial landmark detector
