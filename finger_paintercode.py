import cv2
import mediapipe as mp
import numpy as np

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Canvas for drawing
canvas = None

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Mirror image
    h, w, c = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Convert to RGB for Mediapipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Get index finger tip position (landmark 8)
            x_tip = int(hand_landmarks.landmark[8].x * w)
            y_tip = int(hand_landmarks.landmark[8].y * h)

            # Get index finger PIP joint (landmark 6) to check if finger is up
            x_pip = int(hand_landmarks.landmark[6].x * w)
            y_pip = int(hand_landmarks.landmark[6].y * h)

            # If tip is above PIP → finger is up → draw
            if y_tip < y_pip:
                cv2.circle(frame, (x_tip, y_tip), 8, (0, 0, 255), -1)
                cv2.circle(canvas, (x_tip, y_tip), 8, (255, 0, 0), -1)

    # Merge drawing with webcam feed
    combined = cv2.addWeighted(frame, 0.7, canvas, 0.3, 0)

    cv2.imshow("Finger Painter", combined)

    # Press 'c' to clear the canvas
    key = cv2.waitKey(1) & 0xFF
    if key == ord('c'):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
