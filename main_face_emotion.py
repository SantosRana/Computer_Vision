import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from face_emotion.face_landmark import *
from face_emotion.preprocessing import *
from face_emotion.graph_dataset import *
from face_emotion.connection import FACEMESH_TESSELATION, edge_index
from face_emotion.draw_face import draw_face
from face_emotion.model_architecture import * 
import torch.nn.functional as F 

import numpy as np
import cv2
from collections import deque
import time


# Web Cam Inference
class EmotionRecognizer:
    '''Face Emotion Recognition Service Class'''
    def __init__(self, model_path, device, draw_landmarks):
        self.device = device
        self.model = self._load_model(model_path)
        self.face_landmarker = create_face_landmarker(ROOT / "weights", mode="VIDEO")
        self.draw_landmarks = draw_landmarks

        self.emotion_classes = [
            'angry','disgust','fear',
            'happy','neutral','sad','surprise'
        ]
        self.prob_buffer = deque(maxlen=3)  # last 3 frames

    def _load_model(self, path):
        model = EmotionGCN()
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model
    
    def _predict(self, data):
        if data is None:
            return None, None


        # Predict gesture
        with torch.no_grad():
            logits = self.model(data)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)

        return pred.item(), probs.squeeze().cpu().numpy()

    def process_frame(self, frame, timestamp_ms):
        h, w, _ = frame.shape
        # Convert the BGR image to RGB before processing.
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Wrap into MediaPipe Format
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=img_rgb
        )
        # Extract landmarks (VIDEO mode)
        landmarks = extract_face_landmarks_video(mp_image, self.face_landmarker, timestamp_ms)
        emotion_label = None
        text = ""
        
        if landmarks is not None:
            if self.draw_landmarks:
                frame = draw_face(frame, landmarks, w, h)
            # Normalize (same as training)
            node_features = process_and_normalize_landmarks(landmarks)

            if node_features is None:
                return None, None

            # Keep only 468 landmarks
            node_features = node_features[:468]

            # Compute expression features
            expr = compute_expression_features(node_features)  # shape [5]
            expr = torch.tensor(expr, dtype=torch.float32).unsqueeze(0)  # [1,5]

            # Create PyG Data object
            data = Data(
                x=node_features.float(),
                edge_index=edge_index,
                expr=expr
            )


            data.batch = torch.zeros(node_features.size(0), dtype=torch.long)
            data = data.to(self.device)

            # Predict emotion
            pred, probs = self._predict(data)
            
            if pred is None:
                return None, None

            # Store probabilities
            self.prob_buffer.append(probs)

            # Average probabilities over last frames
            avg_probs = np.mean(self.prob_buffer, axis=0)

            final_pred = np.argmax(avg_probs)
            confidence = avg_probs[final_pred]

            emotion_label = f"{self.emotion_classes[final_pred]} ({confidence:.2f})"
            # All Probabilities Text
            y_offset = 100
            text = ""
            for i, (emotion, prob) in enumerate(zip(self.emotion_classes, avg_probs)):
                text += f"{emotion}: {prob*100:.2f}%\n"
                
        return emotion_label, text
    
def main():
    # Initialize Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = ROOT / "weights" / "emotion_gcn_model.pth"
    
    # Initialize service
    emotion_service = EmotionRecognizer(
    model_path=str(model_path),
    device=device, draw_landmarks=True)

    
    cap = cv2.VideoCapture(0)
    prev_time = 0   # FPS calculation

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mirror the image horizontally (like a mirror)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Predict emotion
        timestamp_ms = int((time.time() * 1000)) 
        emotion, text = emotion_service.process_frame(frame, timestamp_ms)
       
        # FPS calculation
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        
        if emotion:
            cv2.putText(frame, f"Emotion: {emotion}",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                        (0, 255, 0), 2)
            
            # ---- Draw probabilities on mid-right ----

            lines = text.strip().split("\n")

            x_position = w - 160                # adjust width offset
            y_start = h // 2 - (len(lines) * 15) // 2  # vertically centered

            for i, line in enumerate(lines):
                y = y_start + i * 20
                cv2.putText(frame, line,
                            (x_position, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 0, 0),
                            1)

        else:
            cv2.putText(frame, "Emotion: No Face Detected",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                        (0, 255, 255), 2)
        
        cv2.putText(frame, "Press 'q' to Quit",
                    (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255), 2)
        
        cv2.putText(frame, f"FPS: {int(fps)}",
                    (10, frame.shape[0] - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)
        
        cv2.imshow("Emotion Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    
if __name__ == "__main__":
    main()