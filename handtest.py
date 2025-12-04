import cv2
import mediapipe as mp

# ------------------------
# 1. Setup MediaPipe + Webcam
# ------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Open default camera
cap = cv2.VideoCapture(0)

# Create the MediaPipe Hands object
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Jump zone is a rectangle in the bottom-right corner of the screen (in percentages)
JUMP_ZONE_X1 = 0.75   # 75% of width
JUMP_ZONE_Y1 = 0.75   # 75% of height
JUMP_ZONE_X2 = 0.98   # 98% of width
JUMP_ZONE_Y2 = 0.98   # 98% of height

prev_in_jump_zone = False  # to detect "tap" on entering the zone

# ------------------------
# 2. Main Loop
# ------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip horizontally so it feels like a mirror
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run hand detection
    result = hands.process(rgb)

    # These will store fingertip positions
    left_index = None    # (x, y) of left hand index fingertip
    right_index = None   # (x, y) of right hand index fingertip

    # Joystick value from left index: -1 (left) to +1 (right)
    joystick_x = 0.0

    # Jump signal from right index
    jump_tap = False

    # ------------------------
    # 3. Process hands if detected
    # ------------------------
    if result.multi_hand_landmarks and result.multi_handedness:
        # Iterate over each detected hand and its handedness (Left/Right)
        for hand_landmarks, handedness in zip(
            result.multi_hand_landmarks,
            result.multi_handedness
        ):
            label = handedness.classification[0].label  # 'Left' or 'Right'

            # Index fingertip = landmark 8
            index_tip = hand_landmarks.landmark[8]
            x = int(index_tip.x * w)
            y = int(index_tip.y * h)

            # Store positions and choose color based on left/right
            if label == "Left":
                left_index = (x, y)
                color = (255, 0, 0)  # Blue-ish for left
            else:
                right_index = (x, y)
                color = (0, 0, 255)  # Red-ish for right

            # Draw fingertip circle
            cv2.circle(frame, (x, y), 10, color, -1)

            # You can also draw full hand skeleton (optional)
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # ------------------------
    # 4. Left index → joystick value
    # ------------------------
    if left_index:
        lx, ly = left_index

        # Map x position from [0, w] to [-1, 1]
        joystick_x = (lx - w / 2) / (w / 2)
        # Clamp
        joystick_x = max(-1.0, min(1.0, joystick_x))

        # Draw a vertical center line
        cv2.line(frame, (w // 2, 0), (w // 2, h), (200, 200, 200), 1)

        # Display the joystick value
        cv2.putText(frame, f"Joystick: {joystick_x:.2f}",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)

        # Also label left index coordinates
        cv2.putText(frame, f"Left: {left_index}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # ------------------------
    # 5. Right index → jump tap (via jump zone)
    # ------------------------

    # Draw jump zone rectangle in bottom-right
    x1 = int(JUMP_ZONE_X1 * w)
    y1 = int(JUMP_ZONE_Y1 * h)
    x2 = int(JUMP_ZONE_X2 * w)
    y2 = int(JUMP_ZONE_Y2 * h)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

    if right_index:
        rx, ry = right_index

        in_jump_zone = (x1 <= rx <= x2) and (y1 <= ry <= y2)

        # Tap = finger just entered the zone this frame
        if in_jump_zone and not prev_in_jump_zone:
            jump_tap = True

        prev_in_jump_zone = in_jump_zone

        # Label right index coordinates
        cv2.putText(frame, f"Right: {right_index}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # If inside jump zone, show JUMP text there
        if in_jump_zone:
            cv2.putText(frame, "JUMP ZONE",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
    else:
        # No right hand -> reset
        prev_in_jump_zone = False

    # If a tap was detected this frame, show some debug text
    if jump_tap:
        cv2.putText(frame, "Tap detected!",
                    (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)

    # ------------------------
    # 6. Show result and handle quit
    # ------------------------
    cv2.imshow("Hand Test", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ------------------------
# 7. Cleanup
# ------------------------
cap.release()
hands.close()
cv2.destroyAllWindows()
