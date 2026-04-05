import numpy as np
from collections import deque
import time

class WaveDetector:
    """Detect waving gesture based on hand landmark movements over time.
    Logic:
        - Track wrist position over a buffer of frames.
        - Check for horizontal oscillation.      
        - Require a minimum number of direction changes in horizontal movement.
        - Require a minimum average horizontal speed to avoid false positives.
        - Reject sudden large frame-to-frame jumps (to prevent teleport/reposition errors)."""
        
    def __init__(self, buffer_size=30, min_direction_changes=3,
                 min_horizontal_range=0.07, min_speed=0.004, max_frame_jump=0.1):
        '''Initialize the WaveDetector.
        Args:
            buffer_size (int): Number of past frames to track.
            min_direction_changes (int): Minimum number of direction changes to confirm waving.
            min_horizontal_range (float): Minimum horizontal displacement required.
            min_speed (float): Minimum average horizontal speed required.
            max_frame_jump : Max frame jumps 
        '''
        
    
        self.buffer_size = buffer_size
        self.min_direction_changes = min_direction_changes
        self.min_horizontal_range = min_horizontal_range
        self.min_speed = min_speed
        self.max_frame_jump = max_frame_jump
        self.positions_x = deque(maxlen=buffer_size)
        self.positions_y = deque(maxlen=buffer_size)
        
    def update(self, landmarks):
        '''Update the detector with new hand landmarks and check for waving.
        Args:
            landmarks (np.ndarray): Array of shape (21, 3) representing hand landmarks.
        Returns:
            is_waving (bool): True if waving gesture is detected, False otherwise.
        '''
        
        if landmarks is None:
            self.positions_x.clear()
            self.positions_y.clear()
            return False

        # Wrist landmark (index 0)
        wrist_x = landmarks[0, 0]
        wrist_y = landmarks[0, 1]
        
        # Reject sudden teleport-like movement
        if len(self.positions_x) > 0:
            if abs(wrist_x - self.positions_x[-1]) > self.max_frame_jump:
                self.positions_x.clear()
                self.positions_y.clear()
                return False

        self.positions_x.append(wrist_x)
        self.positions_y.append(wrist_y)

        xs = np.array(self.positions_x)
        ys = np.array(self.positions_y)

        dx = np.diff(xs)
        dy = np.diff(ys)

        # Horizontal displacement check
        horizontal_range = xs.max() - xs.min()
        if horizontal_range < self.min_horizontal_range:
            return False

        # Average speed check
        avg_speed = np.mean(np.abs(dx))
        if avg_speed < self.min_speed:
            return False

        # Direction changes
        signs = np.sign(dx)
        direction_changes = np.sum(signs[1:] * signs[:-1] < 0)

        return direction_changes >= self.min_direction_changes