"""
Simple Eye Blink Counter using OpenCV (No dlib required!)
This version uses Haar Cascade classifiers for eye detection

How it works:
- Detects face using Haar Cascade
- Detects eyes within the face region
- Counts when eyes disappear (closed) and reappear (opened)
"""

import cv2
import sys

def main():
    print("=" * 60)
    print("   SIMPLE EYE BLINK COUNTER - Computer Vision Project")
    print("=" * 60)
    print("This program detects and counts your eye blinks!")
    print("Press 'q' to quit | Press 'r' to reset counter")
    print("=" * 60)

    # Load the pre-trained Haar Cascade classifiers
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    # Check if classifiers loaded successfully
    if face_cascade.empty() or eye_cascade.empty():
        print("Error: Could not load Haar Cascade classifiers")
        sys.exit(1)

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

    # Blink detection variables with robust state machine
    blink_counter = 0

    # State tracking
    STATE_EYES_OPEN = "OPEN"
    STATE_EYES_CLOSED = "CLOSED"
    current_state = STATE_EYES_OPEN

    # Frame counters for robust detection
    consecutive_open_frames = 0
    consecutive_closed_frames = 0

    # Thresholds optimized for both normal and rapid blinking
    OPEN_THRESHOLD = 3   # Eyes must be detected open for 3 frames
    CLOSED_THRESHOLD = 3  # Eyes must be closed for 3 frames to confirm "closed" state
    MAX_BLINK_DURATION = 12  # Maximum frames for a blink
    MIN_BLINK_DURATION = 2   # Minimum frames to count as valid blink

    # Track blink duration to filter out non-blinks
    blink_start_frame = 0
    last_blink_time = 0  # Track time since last blink to show feedback

    # Head movement tracking to prevent false blinks during head shaking
    previous_face_center = None
    MOVEMENT_THRESHOLD = 25  # Maximum pixels face can move per frame to count as "stable" (very sensitive!)
    CAMERA_ADJUSTMENT_THRESHOLD = 150  # Large movements indicate camera adjustment
    head_is_stable = True
    camera_is_stable = True

    # Face presence tracking to prevent counting when moving far from camera
    consecutive_face_detected = 0
    consecutive_no_face = 0
    FACE_PRESENCE_THRESHOLD = 3  # Face must be detected for 3 frames before counting blinks (reduced)
    face_is_present = False

    # Stability counter - tracks how long everything has been stable
    consecutive_stable_frames = 0
    STABILITY_REQUIRED = 5  # Need 5 stable frames before counting blinks (reduced for faster start)

    # Cooldown timer - prevents counting immediately after instability
    frames_since_last_instability = 0
    COOLDOWN_PERIOD = 20  # Must wait 20 frames after ANY instability before counting (increased for head shake protection)

    # Track if face was continuously present during blink
    face_lost_during_blink = False

    # Track if we've seen eyes open before starting to track blinks
    eyes_were_recently_open = False
    frames_with_eyes_open = 0
    EYES_OPEN_CONFIRMATION = 3  # Need to see eyes open for 3 frames before tracking blinks (reduced)

    # Eye detection smoothing - prevents jittery detection
    consecutive_eyes_detected = 0
    consecutive_eyes_not_detected = 0
    EYE_DETECTION_THRESHOLD = 5  # Eyes must be detected for 5 consecutive frames to count as "open" (much more stable!)
    EYE_LOSS_THRESHOLD = 3  # Eyes must be lost for 3 consecutive frames to count as "closed"

    while True:
        # Capture frame from webcam
        ret, frame = video_capture.read()

        if not ret:
            print("Error: Failed to capture frame")
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise and improve stability
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Apply histogram equalization to improve detection in varying lighting
        gray = cv2.equalizeHist(gray)

        # Detect faces with balanced parameters for stability and distance
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,      # Balanced scale
            minNeighbors=5,       # Higher for stability (reduces jitter)
            minSize=(40, 40)      # Small enough for far distances
        )

        eyes_detected_now = False
        raw_eyes_detected_this_frame = False  # Raw detection in current frame (before smoothing)
        current_face_center = None
        face_detected_this_frame = len(faces) > 0
        current_movement_distance = 0  # Track for display

        # Track face presence to prevent false blinks when moving far away
        if face_detected_this_frame:
            consecutive_face_detected += 1
            consecutive_no_face = 0

            # Face must be consistently detected before we start counting blinks
            if consecutive_face_detected >= FACE_PRESENCE_THRESHOLD:
                face_is_present = True
        else:
            consecutive_no_face += 1
            consecutive_face_detected = 0

            # If face is lost WHILE we're tracking a potential blink, mark it as invalid
            if current_state == STATE_EYES_CLOSED:
                face_lost_during_blink = True

            # If face is lost for many frames, reset state (much more tolerant)
            if consecutive_no_face > 20:  # Increased from 3 to 20 - much more tolerant
                face_is_present = False
                frames_since_last_instability = 0  # Reset cooldown
                # Reset blink detection state when face is lost
                current_state = STATE_EYES_OPEN
                consecutive_open_frames = 0
                consecutive_closed_frames = 0
                blink_start_frame = 0
                face_lost_during_blink = False
                eyes_were_recently_open = False
                frames_with_eyes_open = 0
                consecutive_eyes_detected = 0
                consecutive_eyes_not_detected = 0
                if consecutive_no_face == 21:  # Only print once
                    print("✗ Face lost for too long - resetting detection")

        # Process each detected face
        for (x, y, w, h) in faces:
            # Calculate face center for movement tracking
            face_center_x = x + w // 2
            face_center_y = y + h // 2
            current_face_center = (face_center_x, face_center_y)

            # Check head stability and camera adjustment
            if previous_face_center is not None:
                # Calculate movement distance
                movement_distance = ((face_center_x - previous_face_center[0])**2 +
                                   (face_center_y - previous_face_center[1])**2)**0.5
                current_movement_distance = int(movement_distance)  # Store for display

                # Check for camera adjustment (large sudden movement)
                if movement_distance > CAMERA_ADJUSTMENT_THRESHOLD:
                    camera_is_stable = False
                    head_is_stable = False
                    consecutive_stable_frames = 0
                    frames_since_last_instability = 0  # Reset cooldown
                    # Reset face presence when camera is adjusted
                    consecutive_face_detected = 0
                    face_is_present = False
                    # Reset blink state - only if we were tracking something
                    if current_state == STATE_EYES_CLOSED or blink_counter > 0:
                        print("✗ Camera adjusted - resetting detection")
                    current_state = STATE_EYES_OPEN
                    consecutive_open_frames = 0
                    consecutive_closed_frames = 0
                    blink_start_frame = 0
                    eyes_were_recently_open = False
                    frames_with_eyes_open = 0
                    consecutive_eyes_detected = 0
                    consecutive_eyes_not_detected = 0
                # Check for normal head movement
                elif movement_distance > MOVEMENT_THRESHOLD:
                    camera_is_stable = True
                    head_is_stable = False
                    consecutive_stable_frames = 0
                    frames_since_last_instability = 0  # Reset cooldown
                else:
                    # Everything is stable
                    camera_is_stable = True
                    head_is_stable = True
            else:
                head_is_stable = True
                camera_is_stable = True
            # Draw rectangle around face with size indicator
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            # Show face size to help user understand detection
            cv2.putText(frame, f"Face:{w}x{h}", (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

            # Region of interest (ROI) - the face area
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]

            # Detect eyes within the face region - Optimized for STABLE detection
            eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.1,     # More conservative scale - very stable
                minNeighbors=7,      # High value for maximum stability (reduces false detections)
                minSize=(10, 10),    # Slightly larger minimum for stability
                maxSize=(int(w*0.7), int(h*0.7))  # Allow larger eyes
            )

            # Filter eyes: only keep those in the upper 70% of face (eyes aren't in lower face)
            valid_eyes = []
            for (ex, ey, ew, eh) in eyes:
                # Eye should be in upper portion of face (not mouth area)
                if ey < h * 0.7:  # Upper 70% of face (very forgiving for far distances)
                    valid_eyes.append((ex, ey, ew, eh))
                else:
                    # Draw rejected eyes in red (too low - probably mouth)
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 0, 200), 1)

            # Further validation: check if we have exactly 2 eyes at similar heights
            if len(valid_eyes) >= 2:
                # Sort eyes by Y coordinate to check if they're aligned
                eyes_sorted = sorted(valid_eyes, key=lambda e: e[1])

                # Take the two most likely eye candidates
                # They should be at similar Y coordinates (horizontal alignment)
                if len(eyes_sorted) >= 2:
                    eye1 = eyes_sorted[0]
                    eye2 = eyes_sorted[1]

                    # Check vertical alignment (eyes should be at similar Y position)
                    y_diff = abs(eye1[1] - eye2[1])

                    # Check horizontal spacing (eyes shouldn't be too close or too far)
                    x_distance = abs((eye1[0] + eye1[2]//2) - (eye2[0] + eye2[2]//2))
                    min_eye_distance = w * 0.1   # At least 10% of face width apart (very forgiving)
                    max_eye_distance = w * 0.95  # At most 95% of face width apart (very wide range)

                    # Eyes should be:
                    # 1. Horizontally aligned (similar Y coordinates)
                    # 2. Reasonably spaced apart
                    if y_diff < h * 0.25 and min_eye_distance < x_distance < max_eye_distance:
                        # Raw detection - eyes found in this frame
                        raw_eyes_detected_this_frame = True

                        # Draw validated eyes with BRIGHT GREEN
                        for (ex, ey, ew, eh) in [eye1, eye2]:
                            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 3)
                            cv2.circle(roi_color, (ex + ew//2, ey + eh//2), 3, (0, 255, 0), -1)
                    else:
                        # Draw rejected eyes in yellow (for debugging)
                        for (ex, ey, ew, eh) in valid_eyes[:2]:
                            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 165, 255), 1)
                            cv2.putText(frame, "?", (x + ex, y + ey - 5),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)

        # Update consecutive counters based on raw detection in this frame
        if raw_eyes_detected_this_frame:
            consecutive_eyes_detected += 1
            consecutive_eyes_not_detected = 0
        else:
            consecutive_eyes_not_detected += 1
            consecutive_eyes_detected = 0

        # Apply temporal smoothing to determine actual eye state
        # Require consistent detection to reduce jitter
        if consecutive_eyes_detected >= EYE_DETECTION_THRESHOLD:
            eyes_detected_now = True
        elif consecutive_eyes_not_detected >= EYE_LOSS_THRESHOLD:
            eyes_detected_now = False
        # Otherwise, maintain previous state (neither threshold met - don't flip)

        # Update previous face center for next frame
        if current_face_center is not None:
            previous_face_center = current_face_center

        # Track overall stability
        if face_is_present and head_is_stable and camera_is_stable:
            consecutive_stable_frames += 1
            frames_since_last_instability += 1
        else:
            consecutive_stable_frames = 0
            frames_since_last_instability = 0

        # Check if system is ready (all conditions stable AND cooldown period passed)
        system_is_ready = (consecutive_stable_frames >= STABILITY_REQUIRED and
                          frames_since_last_instability >= COOLDOWN_PERIOD)

        # Robust blink detection with state machine optimized for rapid blinking
        # CRITICAL: ONLY allow state transitions when system is fully ready and stable
        # This prevents camera adjustments, head movements, or face loss from triggering false blinks

        # FIRST: Check if system is ready - if not, reset everything and SKIP state machine entirely
        if not system_is_ready:
            # System not ready - COMPLETELY DISABLE state machine
            # Reset ALL state machine variables to prevent any partial tracking
            current_state = STATE_EYES_OPEN
            consecutive_open_frames = 0
            consecutive_closed_frames = 0
            blink_start_frame = 0
            face_lost_during_blink = False
            eyes_were_recently_open = False
            frames_with_eyes_open = 0
            consecutive_eyes_detected = 0
            consecutive_eyes_not_detected = 0
            # Don't process any blink detection when system isn't ready
        else:
            # System IS ready - run the state machine
            if eyes_detected_now:
                # System is ready AND eyes are detected
                consecutive_open_frames += 1
                consecutive_closed_frames = 0
                frames_with_eyes_open += 1

                # Check if we've confirmed eyes are open (prevents false blinks on startup)
                if frames_with_eyes_open >= EYES_OPEN_CONFIRMATION:
                    eyes_were_recently_open = True

                # Transition to OPEN state
                if consecutive_open_frames >= OPEN_THRESHOLD:
                    if current_state == STATE_EYES_CLOSED and eyes_were_recently_open:
                        # Eyes reopened after being closed - check if this is a valid blink!

                        # CRITICAL: Check if face was lost during the blink (camera movement)
                        if face_lost_during_blink:
                            print(f"✗ Ignored (face lost during blink - likely camera movement)")
                        # Check blink duration validity
                        elif MIN_BLINK_DURATION <= blink_start_frame <= MAX_BLINK_DURATION:
                            # Count the blink (we already know system is ready AND face was continuous)
                            blink_counter += 1
                            last_blink_time = 0  # Reset feedback timer
                            print(f"✓ Blink #{blink_counter} (duration: {blink_start_frame} frames)")
                        elif blink_start_frame > MAX_BLINK_DURATION:
                            print(f"✗ Ignored (too long, duration: {blink_start_frame} frames)")
                        elif blink_start_frame < MIN_BLINK_DURATION:
                            print(f"✗ Ignored (too short, duration: {blink_start_frame} frames)")
                        # If too short (< MIN_BLINK_DURATION), silently ignore as noise

                    current_state = STATE_EYES_OPEN
                    blink_start_frame = 0
                    face_lost_during_blink = False  # Reset flag for next blink
            else:
                # System is ready BUT eyes are NOT detected (potentially blinking)
                consecutive_closed_frames += 1
                consecutive_open_frames = 0
                frames_with_eyes_open = 0  # Reset - no longer seeing eyes

                # ONLY allow blink detection if we've confirmed eyes were open recently
                if not eyes_were_recently_open:
                    # Haven't confirmed eyes are open yet - don't start tracking blinks
                    pass
                else:
                    # Transition to CLOSED state after consistent non-detection
                    if consecutive_closed_frames >= CLOSED_THRESHOLD:
                        if current_state == STATE_EYES_OPEN:
                            # Eyes just closed - start tracking blink
                            blink_start_frame = consecutive_closed_frames
                            current_state = STATE_EYES_CLOSED
                            face_lost_during_blink = False  # Reset flag at start of new blink
                        else:
                            # Still closed - increment duration
                            blink_start_frame += 1

        # Increment feedback timer
        last_blink_time += 1

        # Display blink counter on screen with flash effect on new blink
        counter_color = (0, 255, 0)
        if last_blink_time < 10:  # Flash green for 10 frames after blink
            counter_color = (0, 255, 255)  # Cyan flash
        cv2.putText(frame, f"Blink Count: {blink_counter}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, counter_color, 2)

        # Display eye status with visual feedback
        if current_state == STATE_EYES_OPEN:
            status = "Eyes: OPEN"
            color = (0, 255, 0)
        else:
            status = "BLINKING!"
            color = (0, 0, 255)

        cv2.putText(frame, status, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Show recent blink indicator
        if last_blink_time < 15:
            cv2.circle(frame, (frame.shape[1] - 30, 30), 15, (0, 255, 255), -1)
            cv2.putText(frame, "!", (frame.shape[1] - 37, 38),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        # Display system status - overall readiness
        if system_is_ready:
            status_text = "SYSTEM: READY"
            status_color = (0, 255, 0)  # Green
            status_bg_color = (0, 100, 0)  # Dark green background
        else:
            # Show both stability and cooldown progress
            stable_progress = f"{consecutive_stable_frames}/{STABILITY_REQUIRED}"
            cooldown_progress = f"{frames_since_last_instability}/{COOLDOWN_PERIOD}"
            status_text = f"WAIT: Stable:{stable_progress} Cool:{cooldown_progress}"
            status_color = (0, 255, 255)  # Yellow
            status_bg_color = (100, 100, 0)  # Dark yellow background

        # Draw background rectangle for status
        cv2.rectangle(frame, (5, 105), (400, 135), status_bg_color, -1)
        cv2.putText(frame, status_text, (10, 125),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

        # Display detailed indicators
        y_pos = 155

        # Face detection count (helps debug)
        face_count = len(faces)
        face_debug_text = f"Faces: {face_count} | No-Face Frames: {consecutive_no_face}"
        cv2.putText(frame, face_debug_text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        y_pos += 20

        # Eyes detection status with stability indicator (helps debug)
        if eyes_detected_now:
            eyes_text = f"Eyes: DETECTED (stable:{consecutive_eyes_detected})"
            eyes_color = (0, 255, 0)
        else:
            eyes_text = f"Eyes: NOT DETECTED (stable:{consecutive_eyes_not_detected})"
            eyes_color = (0, 0, 255)
        cv2.putText(frame, eyes_text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, eyes_color, 2)
        y_pos += 25

        # Movement distance indicator (helps debug jitter issues)
        move_text = f"Movement: {current_movement_distance}px"
        if current_movement_distance > CAMERA_ADJUSTMENT_THRESHOLD:
            move_color = (0, 0, 255)  # Red - too much
        elif current_movement_distance > MOVEMENT_THRESHOLD:
            move_color = (0, 165, 255)  # Orange - moderate
        else:
            move_color = (0, 255, 0)  # Green - stable
        cv2.putText(frame, move_text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, move_color, 1)
        y_pos += 25

        # Show helpful messages
        if face_count == 0:
            cv2.putText(frame, ">> FACE NOT DETECTED! Check: lighting, position, distance", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        elif not camera_is_stable:
            cv2.putText(frame, ">> Don't move the camera! Cooldown active.", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
        elif not face_is_present:
            cv2.putText(frame, ">> Face detected! Stabilizing...", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        elif not head_is_stable:
            cv2.putText(frame, ">> Keep head still!", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
        elif frames_since_last_instability < COOLDOWN_PERIOD:
            remaining = COOLDOWN_PERIOD - frames_since_last_instability
            cv2.putText(frame, f">> Cooldown: {remaining} frames...", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        elif not system_is_ready:
            cv2.putText(frame, ">> Stabilizing, please wait...", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        elif not eyes_were_recently_open:
            remaining = EYES_OPEN_CONFIRMATION - frames_with_eyes_open
            cv2.putText(frame, f">> Confirming eyes: {remaining} frames...", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        elif system_is_ready and not eyes_detected_now:
            cv2.putText(frame, ">> Eyes not detected. Better lighting or adjust angle", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
        else:
            cv2.putText(frame, ">> Ready! Blink normally.", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Display instructions
        cv2.putText(frame, "Press 'Q' to quit | 'R' to reset", (10, frame.shape[0] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Show the frame
        cv2.imshow("Simple Eye Blink Counter", frame)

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
            current_state = STATE_EYES_OPEN
            consecutive_open_frames = 0
            consecutive_closed_frames = 0
            blink_start_frame = 0
            last_blink_time = 0
            previous_face_center = None
            head_is_stable = True
            camera_is_stable = True
            consecutive_face_detected = 0
            consecutive_no_face = 0
            face_is_present = False
            consecutive_stable_frames = 0
            frames_since_last_instability = 0
            face_lost_during_blink = False
            eyes_were_recently_open = False
            frames_with_eyes_open = 0
            consecutive_eyes_detected = 0
            consecutive_eyes_not_detected = 0

    # Clean up
    video_capture.release()
    cv2.destroyAllWindows()
    print("=" * 60)
    print("Application closed successfully")
    print(f"Final blink count: {blink_counter}")
    print("=" * 60)

if __name__ == "__main__":
    main()
