"""
Skeleton Extraction Module
Extracts human pose skeletons from video/camera using MediaPipe
Converts to format compatible with skeleton-based GCN models
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple, Dict
import warnings
import os
warnings.filterwarnings('ignore')

# Try to import MediaPipe Tasks API
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision as mp_vision
    MEDIAPIPE_AVAILABLE = True
except ImportError as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"[WARNING] MediaPipe import failed: {e}")
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"[WARNING] MediaPipe initialization error: {e}")


class SkeletonExtractor:
    """
    Extracts human skeleton pose from video frames using MediaPipe.
    Converts to format suitable for skeleton-based GCN models.
    """
    
    # MediaPipe pose landmarks (33 points)
    # Map to common skeleton joint structure
    JOINT_MAPPING = {
        # Head/Torso
        0: 'nose',
        2: 'left_eye', 5: 'right_eye',
        7: 'left_ear', 8: 'right_ear',
        # Upper body
        11: 'left_shoulder', 12: 'right_shoulder',
        13: 'left_elbow', 14: 'right_elbow',
        15: 'left_wrist', 16: 'right_wrist',
        # Lower body  
        23: 'left_hip', 24: 'right_hip',
        25: 'left_knee', 26: 'right_knee',
        27: 'left_ankle', 28: 'right_ankle'
    }

    # Connections between landmarks (Pairs of indices)
    POSE_CONNECTIONS = [
        # Face
        (0, 2), (2, 5), (5, 0),
        # Torso
        (11, 12), (11, 23), (12, 24), (23, 24),
        # Arms
        (11, 13), (13, 15), (12, 14), (14, 16),
        # Legs
        (23, 25), (25, 27), (24, 26), (26, 28)
    ]
    
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Initialize skeleton extractor.
        
        Args:
            min_detection_confidence: Minimum confidence for pose detection
            min_tracking_confidence: Minimum confidence for pose tracking
        """
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.available = False
        
        if MEDIAPIPE_AVAILABLE:
            try:
                # Initialize Tasks API Pose Landmarker
                model_path = os.path.join(os.path.dirname(__file__), 'pose_landmarker.task')
                if not os.path.exists(model_path):
                     print(f"[SKELETON] ERROR: Model file not found at {model_path}")
                     # Fallback to local if running in the same dir
                     model_path = 'pose_landmarker.task'
                     
                base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
                options = mp_vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_poses=1,
                    min_pose_detection_confidence=min_detection_confidence,
                    min_pose_presence_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence
                )
                self.detector = mp_vision.PoseLandmarker.create_from_options(options)
                
                # Check for drawing utils in the new location
                try:
                    from mediapipe.tasks.python.vision import drawing_utils
                    self.mp_drawing = drawing_utils
                except:
                    self.mp_drawing = None
                    
                self.available = True
                print("[SKELETON] MediaPipe Tasks PoseLandmarker initialized")
            except Exception as e:
                print(f"[SKELETON] Failed to initialize MediaPipe Tasks: {e}")
                self.available = False
        else:
            print("[SKELETON] MediaPipe not available - skeleton extraction disabled")
    
    def extract_skeleton(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Extract skeleton from a single frame.
        
        Args:
            frame: BGR image frame (numpy array)
        
        Returns:
            Dictionary with skeleton data or None if no person detected
        """
        if not self.available:
            return None
        
        try:
            # Convert BGR to RGB and then to MediaPipe Image
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # Process frame
            detection_result = self.detector.detect(mp_image)
            
            if detection_result.pose_landmarks:
                # Extract first detected pose
                landmarks = detection_result.pose_landmarks[0]
                
                # Convert to numpy array format: (num_joints, 3) - (x, y, z)
                # Normalize coordinates to [0, 1] range
                skeleton_data = np.zeros((33, 3))
                visibility_scores = np.zeros(33)
                
                for i, landmark in enumerate(landmarks):
                    skeleton_data[i] = [landmark.x, landmark.y, landmark.z]
                    visibility_scores[i] = landmark.visibility
                
                # Select key joints for skeleton model (25 joints commonly used)
                # Map MediaPipe 33 points to 25-joint skeleton format
                key_joints = self._extract_key_joints(skeleton_data, visibility_scores)
                
                return {
                    'skeleton': key_joints,  # (25, 3) array
                    'full_skeleton': skeleton_data,  # (33, 3) array
                    'visibility': visibility_scores,
                    'has_person': True,
                    'landmarks': landmarks  # List of NormalizedLandmarks
                }
            else:
                # Log only every 30 frames to avoid spamming
                from datetime import datetime
                if not hasattr(self, '_last_print_time') or (datetime.now() - self._last_print_time).seconds > 1:
                    print("[SKELETON] MediaPipe running, but NO person detected in frame.")
                    self._last_print_time = datetime.now()
                return {
                    'skeleton': None,
                    'full_skeleton': None,
                    'visibility': None,
                    'has_person': False,
                    'landmarks': None
                }
        
        except Exception as e:
            print(f"[SKELETON] Error extracting skeleton: {e}")
            return None
    
    def _extract_key_joints(self, mp_landmarks: np.ndarray, visibility: np.ndarray) -> np.ndarray:
        """
        Extract fixed 25 joints from 33 MediaPipe landmarks.
        Uses a stable mapping compatible with standard skeleton models and heuristics.
        Indices 0-24 correspond to fixed body parts.
        """
        # mp_landmarks is (33, 3)
        key_joints = np.zeros((25, 3))
        
        # Helper to get average position of multiple landmarks
        def get_avg(indices):
            return np.mean(mp_landmarks[indices], axis=0)

        # MAPPING TO STANDARD 25-JOINT FORMAT
        # 0: Spine Base (Hips center)
        key_joints[0] = get_avg([23, 24])
        # 1: Spine Mid
        key_joints[1] = get_avg([11, 12, 23, 24])
        # 2: Neck
        key_joints[2] = get_avg([11, 12])
        # 3: Head (Nose)
        key_joints[3] = mp_landmarks[0]
        
        # Left Side
        key_joints[4] = mp_landmarks[11]  # Shoulder
        key_joints[5] = mp_landmarks[13]  # Elbow
        key_joints[6] = mp_landmarks[15]  # Wrist
        key_joints[7] = mp_landmarks[17]  # Hand (Pinky)
        
        # Right Side
        key_joints[8] = mp_landmarks[12]  # Shoulder
        key_joints[9] = mp_landmarks[14]  # Elbow
        key_joints[10] = mp_landmarks[16] # Wrist
        key_joints[11] = mp_landmarks[18] # Hand (Pinky)
        
        # Lower Left
        key_joints[12] = mp_landmarks[23] # Hip
        key_joints[13] = mp_landmarks[25] # Knee
        key_joints[14] = mp_landmarks[27] # Ankle
        key_joints[15] = mp_landmarks[31] # Foot (Heel)
        
        # Lower Right
        key_joints[16] = mp_landmarks[24] # Hip
        key_joints[17] = mp_landmarks[26] # Knee
        key_joints[18] = mp_landmarks[28] # Ankle
        key_joints[19] = mp_landmarks[32] # Foot (Heel)
        
        # Refined Center/Limbs
        key_joints[20] = get_avg([11, 12]) # Shoulder center
        key_joints[21] = mp_landmarks[19] # Left Index
        key_joints[22] = mp_landmarks[21] # Left Thumb
        key_joints[23] = mp_landmarks[20] # Right Index
        key_joints[24] = mp_landmarks[22] # Right Thumb
        
        return key_joints
    
    def extract_sequence(self, frames: List[np.ndarray], sequence_length: int = 300) -> Optional[np.ndarray]:
        """
        Extract skeleton sequence from multiple frames.
        
        Args:
            frames: List of video frames
            sequence_length: Target sequence length (padding/trimming as needed)
        
        Returns:
            Skeleton sequence array: (sequence_length, num_joints, 3) or None
        """
        if not self.available:
            return None
        
        skeletons = []
        for frame in frames:
            result = self.extract_skeleton(frame)
            if result and result['has_person']:
                skeletons.append(result['skeleton'])
            else:
                # Pad with zeros if no person detected
                skeletons.append(np.zeros((25, 3)))
        
        if not skeletons:
            return None
        
        # Convert to numpy array
        sequence = np.array(skeletons)
        
        # Ensure sequence length matches target
        if len(sequence) > sequence_length:
            # Sample evenly from sequence
            indices = np.linspace(0, len(sequence) - 1, sequence_length, dtype=int)
            sequence = sequence[indices]
        elif len(sequence) < sequence_length:
            # Pad with last frame
            padding = np.repeat(sequence[-1:], sequence_length - len(sequence), axis=0)
            sequence = np.vstack([sequence, padding])
        
        # Reshape to (sequence_length, num_joints, 3)
        return sequence.reshape(sequence_length, 25, 3)
    
    def draw_skeleton(self, frame: np.ndarray, skeleton_result: Optional[Dict]) -> np.ndarray:
        """
        Draw skeleton landmarks on frame.
        
        Args:
            frame: Original frame
            skeleton_result: Result from extract_skeleton()
        
        Returns:
            Frame with skeleton drawn
        """
        try:
            annotated_frame = frame.copy()
            h, w = frame.shape[:2]
            
            # Draw connections (lines)
            for start_idx, end_idx in self.POSE_CONNECTIONS:
                start_landmark = skeleton_result['landmarks'][start_idx]
                end_landmark = skeleton_result['landmarks'][end_idx]
                
                # Check visibility if needed (skipping for now)
                p1 = (int(start_landmark.x * w), int(start_landmark.y * h))
                p2 = (int(end_landmark.x * w), int(end_landmark.y * h))
                
                # Draw line with specialized color (Light blue for connections)
                cv2.line(annotated_frame, p1, p2, (255, 100, 0), 3)

            # Draw joints (circles)
            for i, landmark in enumerate(skeleton_result['landmarks']):
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                
                # Highlight key joints in green, others in blue
                color = (0, 255, 0) if i in self.JOINT_MAPPING else (255, 0, 0)
                radius = 4 if i in self.JOINT_MAPPING else 2
                cv2.circle(annotated_frame, (x, y), radius, color, -1)
                    
            return annotated_frame
        except Exception as e:
            print(f"[SKELETON] Error drawing skeleton: {e}")
            return frame
    
    def is_available(self) -> bool:
        """Check if skeleton extraction is available."""
        return self.available
    
    def close(self):
        """Close resources."""
        if self.available:
            self.detector.close()


def create_skeleton_extractor():
    """Factory function to create skeleton extractor."""
    return SkeletonExtractor()


# Test function
if __name__ == "__main__":
    print("=" * 70)
    print("SKELETON EXTRACTOR - TEST")
    print("=" * 70)
    
    extractor = SkeletonExtractor()
    
    if not extractor.is_available():
        print("\n[ERROR] Skeleton extraction not available")
        print("Install MediaPipe: pip install mediapipe")
        exit(1)
    
    print("\n[OK] Skeleton extractor initialized")
    print("\nOpening webcam for testing...")
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        exit(1)
    
    print("[OK] Webcam opened")
    print("Press 'q' to quit\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract skeleton
            result = extractor.extract_skeleton(frame)
            
            if result and result['has_person']:
                skeleton = result['skeleton']
                print(f"[SKELETON] Detected - Shape: {skeleton.shape}, Mean visibility: {result['visibility'].mean():.2f}")
                
                # Draw skeleton
                frame = extractor.draw_skeleton(frame, result)
                
                # Display info
                cv2.putText(frame, "Skeleton Detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No Person Detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Skeleton Extraction Test', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\n[INTERRUPTED]")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        extractor.close()
        print("\n[OK] Test completed")
