"""
Eye Blink Counter using Computer Vision
This script detects eye blinks in real-time and counts them!

How it works:
- Uses facial landmarks to locate eyes
- Calculates Eye Aspect Ratio (EAR)
- When EAR drops below threshold = eye closed
- Counts complete blinks (close -> open)
"""

import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from imutils import face_utils
import sys
import os
import urllib.request
import tarfile

def download_landmarks_model():
    """Download the facial landmarks predictor model if it doesn't exist"""
    model_file = "shape_predictor_68_face_landmarks.dat"
    compressed_file = "shape_predictor_68_face_landmarks.dat.bz2"

    if not os.path.exists(model_file):
        print("Downloading facial landmarks model... (this may take a few minutes)")
        print("File size: ~65MB")

        url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"

        try:
            # Download the compressed file
            urllib.request.urlretrieve(url, compressed_file)
            print("Download complete! Extracting...")

            # Extract the file
            import bz2
            with bz2.open(compressed_file, 'rb') as source:
                with open(model_file, 'wb') as dest:
                    dest.write(source.read())

            # Remove compressed file
            os.remove(compressed_file)
            print("Model ready!")

        except Exception as e:
            print(f"Error downloading model: {e}")
            print("\nAlternative: Download manually from:")
            print("http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            sys.exit(1)

    return model_file

def eye_aspect_ratio(eye):
    """
    Calculate the Eye Aspect Ratio (EAR)

    The eye landmark points form a shape like this:
         p2    p3
       p1        p4
         p5    p6

    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    When eye is open: EAR ~0.3
    When eye is closed: EAR ~0.0
    """
    # Calculate vertical distances
    vertical_1 = distance.euclidean(eye[1], eye[5])
    vertical_2 = distance.euclidean(eye[2], eye[4])

    # Calculate horizontal distance
    horizontal = distance.euclidean(eye[0], eye[3])

    # Calculate Eye Aspect Ratio
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear

def main():
    print("=" * 60)
    print("       EYE BLINK COUNTER - Computer Vision Project")
    print("=" * 60)
    print("This program detects and counts your eye blinks!")
    print("Press 'q' to quit | Press 'r' to reset counter")
    print("=" * 60)

    # Download landmarks model if needed
    model_file = download_landmarks_model()

    # Initialize dlib's face detector and facial landmarks predictor
    print("Loading face detector...")
    detector = dlib.get_frontal_face_detector()

    print("Loading facial landmarks predictor...")
    predictor = dlib.shape_predictor(model_file)

    # Get the indexes of facial landmarks for left and right eye
    # The 68 facial landmarks include:
    # Right eye: points 36-41
    # Left eye: points 42-47
    (left_eye_start, left_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (right_eye_start, right_eye_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

    # Eye Aspect Ratio threshold
    # If EAR falls below this value, the eye is considered closed
    EAR_THRESHOLD = 0.25

    # Number of consecutive frames the eye must be below threshold to count as blink
    CONSECUTIVE_FRAMES = 3

    # Initialize counters
    blink_counter = 0
    frame_counter = 0

    # Initialize webcam
    print("Starting webcam...")
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("Error: Could not access the webcam")
        sys.exit(1)

    print("Webcam started successfully!")
    print("=" * 60)
    print("Look at the camera and start blinking!")
    print("=" * 60)

    while True:
        # Capture frame from webcam
        ret, frame = video_capture.read()

        if not ret:
            print("Error: Failed to capture frame")
            break

        # Resize frame for faster processing
        frame = cv2.resize(frame, (640, 480))

        # Convert to grayscale (face detection works better on grayscale)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale frame
        faces = detector(gray, 0)

        # Process each detected face
        for face in faces:
            # Get facial landmarks
            shape = predictor(gray, face)
            shape = face_utils.shape_to_np(shape)

            # Extract left and right eye coordinates
            left_eye = shape[left_eye_start:left_eye_end]
            right_eye = shape[right_eye_start:right_eye_end]

            # Calculate Eye Aspect Ratio for both eyes
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)

            # Average the EAR for both eyes
            ear = (left_ear + right_ear) / 2.0

            # Draw contours around the eyes
            left_eye_hull = cv2.convexHull(left_eye)
            right_eye_hull = cv2.convexHull(right_eye)
            cv2.drawContours(frame, [left_eye_hull], -1, (0, 255, 0), 1)
            cv2.drawContours(frame, [right_eye_hull], -1, (0, 255, 0), 1)

            # Check if EAR is below threshold (eye is closed)
            if ear < EAR_THRESHOLD:
                frame_counter += 1

                # Display "BLINKING" text
                cv2.putText(frame, "BLINKING!", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                # If eyes were closed for enough consecutive frames, count as blink
                if frame_counter >= CONSECUTIVE_FRAMES:
                    blink_counter += 1
                    print(f"Blink detected! Total blinks: {blink_counter}")

                # Reset frame counter
                frame_counter = 0

            # Display EAR value (for debugging/understanding)
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 120),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Display blink counter on screen
        cv2.putText(frame, f"Blink Count: {blink_counter}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Display instructions
        cv2.putText(frame, "Press 'Q' to quit | 'R' to reset", (10, 460),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show the frame
        cv2.imshow("Eye Blink Counter - Computer Vision", frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        # Quit on 'q'
        if key == ord('q'):
            print("\nQuitting application...")
            print(f"Total blinks detected: {blink_counter}")
            break

        # Reset counter on 'r'
        elif key == ord('r'):
            print("\nCounter reset!")
            blink_counter = 0
            frame_counter = 0

    # Clean up
    video_capture.release()
    cv2.destroyAllWindows()
    print("=" * 60)
    print("Application closed successfully")
    print(f"Final blink count: {blink_counter}")
    print("=" * 60)

if __name__ == "__main__":
    main()
