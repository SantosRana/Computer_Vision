import matplotlib.pyplot as plt
import cv2
import numpy as np
# Define MediaPipe face connections (468 landmarks)
from .connection import FACEMESH_TESSELATION, edge_index

def draw_landmarks_with_edges(landmarks, edge_index, title="Landmarks + Graph Edges"):
    """
    Visualize facial landmarks with graph edges overlay.
    
    Args:
        landmarks (torch.Tensor): Shape [N, 2] or [N, 3]
        edge_index (torch.Tensor): Shape [2, E] with edge connections
    """
    lm = landmarks.cpu().numpy()
    
    # Plot landmarks
    plt.scatter(lm[:, 0], lm[:, 1], s=10, c='blue')
    
    # Plot edges
    for u, v in edge_index.t().cpu().numpy():
        x_coords = [lm[u, 0], lm[v, 0]]
        y_coords = [lm[u, 1], lm[v, 1]]
        plt.plot(x_coords, y_coords, c='gray', linewidth=0.5)
    
    plt.gca().invert_yaxis()  # Flip Y-axis to match image coordinates
    plt.title(title)
    plt.axis('equal')
    plt.show()
    


def draw_face(annotated_image, face_landmarks_array, width, height, label="Face"):
    """
    Draw landmarks, connections, bounding box, and label for a face.
    - face_landmarks_array: numpy array of shape (468,3) or (468,2)
    - width, height: image dimensions
    - label: optional label (e.g., 'Face')
    """
    color = (0, 255, 0)  # Green for face

    # Draw landmarks
    for lm in face_landmarks_array:
        cx, cy = int(lm[0] * width), int(lm[1] * height)
        cv2.circle(annotated_image, (cx, cy), 1, color, -1)

    # Draw connections
    for start, end in FACEMESH_TESSELATION:
        x1, y1 = int(face_landmarks_array[start][0] * width), int(face_landmarks_array[start][1] * height)
        x2, y2 = int(face_landmarks_array[end][0] * width), int(face_landmarks_array[end][1] * height)
        cv2.line(annotated_image, (x1, y1), (x2, y2), (200, 255, 200), 1)

    # Bounding box
    x_coords = face_landmarks_array[:,0] * width
    y_coords = face_landmarks_array[:,1] * height
    x_min, x_max = int(x_coords.min()), int(x_coords.max())
    y_min, y_max = int(y_coords.min()), int(y_coords.max())

    cv2.rectangle(annotated_image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 1)

    # Label
    cv2.putText(annotated_image, label,
                (x_min, y_min - 10), cv2.FONT_HERSHEY_DUPLEX,
                0.8, color, 2, cv2.LINE_AA)

    return annotated_image