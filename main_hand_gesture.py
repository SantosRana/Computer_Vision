import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

# Hand Gesture Recognition Imports
from hand_gesture.model_architecture import LandmarkClassifier
from hand_gesture.waving import WaveDetector
from hand_gesture.hand_landmark import create_hand_landmarker, extract_hand_landmarks_video
from hand_gesture.hand_landmark import *                 # Hand Landmark Extraction Model
from hand_gesture.preprocessing import *                 # Landmark Extraction and Preprocessing Functions
from hand_gesture.draw_hand import draw_hand                    # Draw Hand Landmarks on Frame
import time
# Hand Gesture Recognition Service

class GestureRecognizer:
    '''Hand Gesture Recognition Service Class'''
    def __init__(self, model_path, device):
        self.device = device
        self.model = self._load_model(model_path)
        self.hand_landmarker = create_hand_landmarker(ROOT / "weights", mode="VIDEO")
        self.wave_detector = WaveDetector()
        
        self.gesture_classes = [
            'call','dislike','fist','four','like',
            'mute','ok','one','palm','peace',
            'rock','stop','three'
        ]

    def _load_model(self, path):
        model = LandmarkClassifier(
            input_size=63,
            hidden_sizes=[128, 64, 32],
            output_size=13
        )
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model
    
    def _predict(self, node_features):
        if node_features is None:
            return None, None
        # Add batch dimension → [1, input_size]
        input_tensor = node_features.unsqueeze(0).to(self.device)

        # Predict gesture
        with torch.no_grad():
            logits = self.model(input_tensor)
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

        # --Hand Gesture Recognition---
        hand_landmarks, handedness = extract_hand_landmarks_video(
            mp_image, self.hand_landmarker, timestamp_ms)

        gesture_label = None

        if hand_landmarks is not None:
            # Draw landmarks
            hand_landmarks = hand_landmarks.reshape(-1, 3)
            frame = draw_hand(frame, hand_landmarks, handedness, w, h, flip_applied=True)
            # ---- Normalize (same as training) ----
            node_features = process_and_normalize_landmarks(hand_landmarks)
            
            # Preprocess hand landmarks and predict gesture
            pred, probs = self._predict(node_features)
    
            
            if pred is not None:
                # Wave detection
                gesture_name = self.gesture_classes[pred]
                is_waving = self.wave_detector.update(hand_landmarks)

                if gesture_name in ("palm", "stop") and is_waving:
                    gesture_label = "Waving!"
                else:
                    confidence = probs[pred]
                    gesture_label = f"{gesture_name} ({confidence:.2f})"
                    
        return gesture_label

# Main function to run real-time multimodal recognition
def main():
    # Initialize Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = ROOT / "weights" / "hand_gesture_model.pth"

    # Initialize Services
    gesture_service = GestureRecognizer(
        model_path=str(model_path),
        device=device
    )
    cap = cv2.VideoCapture(0)
    prev_time = 0   # FPS calculation
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mirror the image horizontally (like a mirror)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Predict gesture
        timestamp_ms = int((time.time() * 1000)) 
        gesture = gesture_service.process_frame(frame, timestamp_ms)
        
        # FPS calculation
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        
        if gesture:
            cv2.putText(frame, f"Gesture: {gesture}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 255), 2)
            
        else:
            cv2.putText(frame, "Gesture: No Hand Detected",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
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
        
        cv2.imshow("Hand Gestureq Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    
if __name__ == "__main__":
    main()