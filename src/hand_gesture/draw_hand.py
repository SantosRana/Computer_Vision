import cv2
import numpy as np

# Define MediaPipe hand connections (21 landmarks)
HAND_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4),       # Thumb
    (0,5), (5,6), (6,7), (7,8),       # Index
    (0,9), (9,10), (10,11), (11,12),  # Middle
    (0,13), (13,14), (14,15), (15,16),# Ring
    (0,17), (17,18), (18,19), (19,20) # Pinky
]

def draw_hand(annotated_image, hand_landmarks_array, handedness, width, height, flip_applied=False):
    """
    Draw landmarks, connections, bounding box, and handedness label for a single hand.
    - hand_landmarks_array: numpy array of shape (21,3)
    - handedness: "Left" or "Right"
    - flip_applied: True if cv2.flip(frame,1) was used
    """
    # Correct handedness if frame was flipped
    label = handedness
    if flip_applied:
        label = "Left" if handedness == "Right" else "Right"

    # Pick color based on handedness
    color = (255, 0, 0) if label == "Left" else (0, 0, 255)

    # Draw landmarks
    for lm in hand_landmarks_array:
        cx, cy = int(lm[0] * width), int(lm[1] * height)
        cv2.circle(annotated_image, (cx, cy), 3, color, -1)

    # Draw connections
    for start, end in HAND_CONNECTIONS:
        x1, y1 = int(hand_landmarks_array[start][0] * width), int(hand_landmarks_array[start][1] * height)
        x2, y2 = int(hand_landmarks_array[end][0] * width), int(hand_landmarks_array[end][1] * height)
        cv2.line(annotated_image, (x1, y1), (x2, y2), color, 2)

    # Bounding box
    x_coords = hand_landmarks_array[:,0] * width
    y_coords = hand_landmarks_array[:,1] * height
    x_min, x_max = int(x_coords.min()), int(x_coords.max())
    y_min, y_max = int(y_coords.min()), int(y_coords.max())

    cv2.rectangle(annotated_image, (x_min, y_min), (x_max, y_max), color, 2)

    # Label
    cv2.putText(annotated_image, label,
                (x_min, y_min - 10), cv2.FONT_HERSHEY_DUPLEX,
                1, color, 2, cv2.LINE_AA)

    return annotated_image
