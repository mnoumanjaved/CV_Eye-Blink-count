"""
Advanced Face Detection using OpenCV DNN (Deep Neural Network)
This script uses a deep learning model to detect faces at ANY angle - tilted, sideways, partial, etc.
Much more accurate than traditional Haar Cascade classifiers!
"""

import cv2
import sys
import os
import urllib.request

def download_model_files():
    """Download the DNN model files if they don't exist"""
    model_file = "res10_300x300_ssd_iter_140000.caffemodel"
    config_file = "deploy.prototxt"

    base_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/"

    # Download model file if it doesn't exist
    if not os.path.exists(model_file):
        print(f"Downloading {model_file}... (this may take a minute)")
        try:
            urllib.request.urlretrieve(
                base_url + model_file,
                model_file
            )
            print(f"Downloaded {model_file} successfully!")
        except Exception as e:
            print(f"Error downloading model file: {e}")
            sys.exit(1)

    # Download config file if it doesn't exist
    if not os.path.exists(config_file):
        print(f"Downloading {config_file}...")
        try:
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
                config_file
            )
            print(f"Downloaded {config_file} successfully!")
        except Exception as e:
            print(f"Error downloading config file: {e}")
            sys.exit(1)

    return config_file, model_file

def main():
    print("Starting Advanced Face Detection (DNN)...")
    print("This model can detect faces at ANY angle - even tilted or sideways!")
    print("Press 'q' to quit the application")
    print("-" * 60)

    # Download model files if needed
    config_file, model_file = download_model_files()

    # Load the DNN model
    # This uses a pre-trained Caffe model based on Single Shot Detector (SSD) framework
    # with ResNet-10 architecture as backbone
    print("Loading DNN model...")
    try:
        net = cv2.dnn.readNetFromCaffe(config_file, model_file)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # Initialize the webcam (0 is usually the default camera)
    video_capture = cv2.VideoCapture(0)

    # Check if the webcam opened successfully
    if not video_capture.isOpened():
        print("Error: Could not access the webcam")
        sys.exit(1)

    print("Webcam started successfully!")
    print("-" * 60)

    # Confidence threshold - only show detections above this confidence
    confidence_threshold = 0.5

    # Main loop - process frames continuously
    while True:
        # Capture frame-by-frame from the webcam
        ret, frame = video_capture.read()

        # If frame reading failed, break the loop
        if not ret:
            print("Error: Failed to capture frame")
            break

        # Get frame dimensions
        (h, w) = frame.shape[:2]

        # Prepare the frame for the DNN model
        # Create a blob from the image:
        # - Resize to 300x300 (model input size)
        # - Scale pixel values to [0, 1] by dividing by 255
        # - Subtract mean values (104, 177, 123) for normalization
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )

        # Pass the blob through the network to get detections
        net.setInput(blob)
        detections = net.forward()

        face_count = 0

        # Loop through all detections
        for i in range(detections.shape[2]):
            # Extract the confidence (probability) of the detection
            confidence = detections[0, 0, i, 2]

            # Filter out weak detections by ensuring confidence is above threshold
            if confidence > confidence_threshold:
                face_count += 1

                # Get the bounding box coordinates
                # The coordinates are normalized (0-1), so multiply by frame dimensions
                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                (startX, startY, endX, endY) = box.astype("int")

                # Ensure the bounding boxes are within the frame dimensions
                startX = max(0, startX)
                startY = max(0, startY)
                endX = min(w, endX)
                endY = min(h, endY)

                # Draw a green rectangle around the face
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                # Display confidence percentage above the rectangle
                text = f"{confidence * 100:.1f}%"
                y = startY - 10 if startY - 10 > 10 else startY + 10
                cv2.putText(frame, text, (startX, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)

        # Display the count of faces detected
        cv2.putText(frame, f'Faces detected: {face_count}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display the resulting frame with face detection rectangles
        cv2.imshow('Advanced Face Detection (DNN) - Press Q to quit', frame)

        # Wait for 1ms and check if 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting application...")
            break

    # Clean up: release the webcam and close all windows
    video_capture.release()
    cv2.destroyAllWindows()
    print("Application closed successfully")

if __name__ == "__main__":
    main()
