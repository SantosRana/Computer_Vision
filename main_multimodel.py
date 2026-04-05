# Web Cam Real-time Multimodel System
# Import Necessary Libraries and Modules
import cv2
import time
import torch

# Import Face Emotion and Hand Gesture classes
from main_face_emotion import EmotionRecognizer
from main_hand_gesture import GestureRecognizer

# Combined class
class MultimodalRecognizer:
    '''Multimodal Recognition Service Class'''
    
    def __init__(self, gesture_service, emotion_service):
        """
        Initialize the multimodal recognizer with gesture and emotion services.
        
        Args:
            gesture_service: Instance of GestureRecognizer for hand gesture detection.
            emotion_service: Instance of EmotionRecognizer for facial emotion detection.
        """

        self.gesture_service = gesture_service
        self.emotion_service = emotion_service

    def process(self, frame, timestamp_ms):
        """
        Process a single frame to recognize both gestures and emotions.
        
        Args:
            frame: Input image/frame (e.g., from webcam or video stream).
            timestamp_ms: Timestamp in milliseconds for synchronization.
        
        Returns:
            tuple: (gesture, emotion, text)
                - gesture: Predicted hand gesture label.
                - emotion: Predicted facial emotion label.
                - text: Optional textual output (e.g., emotion description).
        """

        
        # Run gesture recognition on the frame
        gesture = self.gesture_service.process_frame(frame, timestamp_ms)
         # Run emotion recognition on the frame
        emotion, text = self.emotion_service.process_frame(frame, timestamp_ms)
        return gesture, emotion, text

# Main function to run real-time multimodal recognition
def main():
    
    # Initialize Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")  # Apple Silicon (M1/M2/M3) GPU
    else:
        device = torch.device("cpu")

    print("Using device:", device)


    # Initialize Services
    gesture_service = GestureRecognizer(
        model_path="weights/hand_gesture_model.pth",
        device=device
    )
    emotion_service = EmotionRecognizer(
        model_path="weights/emotion_gcn_model.pth",
        device=device, draw_landmarks=False  # Initialize to visualize landmarks on face
    )
    # Combine both services into a multimodal recognizer
    multimodal_recognizer = MultimodalRecognizer(
        gesture_service=gesture_service,
        emotion_service=emotion_service
    )

    # Start Video Capture
    cap = cv2.VideoCapture(0)
    prev_time = 0   # FPS calculation
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_ms = int(time.time() * 1000)
        frame = cv2.flip(frame, 1)
        gesture, emotion, text = multimodal_recognizer.process(frame, timestamp_ms)
        
        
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
        if emotion:
            cv2.putText(frame, f"Emotion: {emotion}",
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                        (0, 255, 0), 2)
            
            # ---- Draw probabilities on mid-right ----
            h, w, _ = frame.shape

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
        
        cv2.imshow("Multimodal Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    
    
if __name__ == "__main__":
    main()