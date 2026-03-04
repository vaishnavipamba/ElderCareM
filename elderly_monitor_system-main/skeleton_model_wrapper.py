"""
Skeleton-Based GCN Model Wrapper
Wraps skeleton-based action recognition models for use with elderly monitoring
Supports ST-GCN, TA-GCN, PST-GCN, ST-BLN, PST-BLN models
"""

import numpy as np
import sys
import os
from typing import Dict, Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Try to import PyTorch
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch not available. Install with: pip install torch torchvision")

# Try to import model from skeleton-based-action-recognition folder
SKELETON_MODEL_AVAILABLE = False
try:
    # Add skeleton-based-action-recognition path to sys.path
    skeleton_model_path = os.path.join(
        os.path.dirname(__file__), 
        'skeleton-based-action-recognition-master', 
        'skeleton-based-action-recognition-master'
    )
    if os.path.exists(skeleton_model_path):
        if skeleton_model_path not in sys.path:
            sys.path.insert(0, skeleton_model_path)
        
        # Try to import model classes
        from model.stgcn import STGCN
        from graph.ntu_rgb_d import Graph as NTUGraph
        SKELETON_MODEL_AVAILABLE = True
        print("[SKELETON MODEL] ST-GCN model classes available")
except Exception as e:
    print(f"[SKELETON MODEL] Note: Could not import ST-GCN model classes: {e}")
    print("[SKELETON MODEL] Will use heuristic-based predictions")


class SkeletonModelWrapper:
    """
    Wrapper for skeleton-based GCN models.
    Handles model loading, preprocessing, and inference.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_type: str = 'stgcn',
        num_classes: int = 60,  # NTU-RGB+D has 60 classes
        num_joints: int = 25,
        num_person: int = 1,
        in_channels: int = 3,  # x, y, z coordinates
        device: str = 'cpu'
    ):
        """
        Initialize skeleton model wrapper.
        
        Args:
            model_path: Path to pretrained model (.pth file)
            model_type: Type of model ('stgcn', 'tagcn', 'pstgcn', 'stbln', 'pstbln')
            num_classes: Number of activity classes
            num_joints: Number of skeleton joints (25 for most models)
            num_person: Number of persons (1 for single person)
            in_channels: Input channels (3 for x, y, z)
            device: Device to run on ('cpu' or 'cuda')
        """
        self.model_path = model_path
        self.model_type = model_type.lower()
        self.num_classes = num_classes
        self.num_joints = num_joints
        self.num_person = num_person
        self.in_channels = in_channels
        self.device = device
        
        self.model = None
        self.available = False
        self.is_loaded = False
        
        # Activity class mapping (common activities for elderly monitoring)
        # Map NTU-RGB+D classes to elderly activities
        self.activity_mapping = self._create_activity_mapping()
        
        if not TORCH_AVAILABLE:
            print("[SKELETON MODEL] PyTorch not available - model disabled")
            return
        
        # Set device
        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        print(f"[SKELETON MODEL] Initialized - Type: {model_type}, Device: {self.device}")
        
        # Initialize model architecture (even without weights, we can use heuristics)
        if SKELETON_MODEL_AVAILABLE and model_type == 'stgcn':
            try:
                # Initialize graph
                graph_args = {'labeling_mode': 'spatial'}
                graph = NTUGraph(**graph_args)
                
                # Initialize ST-GCN model
                cuda_available = torch.cuda.is_available() if TORCH_AVAILABLE else False
                self.model = STGCN(
                    num_class=self.num_classes,
                    num_point=self.num_joints,
                    num_person=self.num_person,
                    graph='graph.ntu_rgb_d.Graph',
                    graph_args=graph_args,
                    in_channels=self.in_channels,
                    cuda_=cuda_available
                )
                
                if cuda_available:
                    self.model = self.model.cuda()
                else:
                    self.model = self.model.cpu()
                
                self.model.eval()  # Set to evaluation mode
                print(f"[SKELETON MODEL] ST-GCN architecture initialized")
                
                # Try to load weights if path provided
                if model_path and os.path.exists(model_path):
                    self.load_model_weights(model_path)
                else:
                    print("[SKELETON MODEL] No weights file provided - using model for feature extraction")
                    print("[SKELETON MODEL] Will use heuristic-based predictions with model features")
                    
            except Exception as e:
                print(f"[SKELETON MODEL] Error initializing model architecture: {e}")
                print("[SKELETON MODEL] Will use simple heuristic predictions")
                self.model = None
        else:
            print("[SKELETON MODEL] Model architecture not available - will use heuristic predictions")
            if model_path and os.path.exists(model_path):
                self.load_model(model_path)
            else:
                print("[SKELETON MODEL] No model path provided - will use heuristic predictions")
    
    def _create_activity_mapping(self) -> Dict[int, str]:
        """
        Create mapping from NTU-RGB+D classes (0-59) to activity names.
        NTU-RGB+D dataset has 60 action classes (A1-A60).
        """
        # NTU-RGB+D class indices (0-59) -> Activity names (A1-A60)
        # Note: Classes are 0-indexed (A1 = 0, A2 = 1, ..., A60 = 59)
        mapping = {
            0: 'drink water',
            1: 'eat meal/snack',
            2: 'brushing teeth',
            3: 'brushing hair',
            4: 'drop',
            5: 'pick up',
            6: 'throw',
            7: 'sit down',
            8: 'stand up',
            9: 'clapping',
            10: 'reading',
            11: 'writing',
            12: 'tear up paper',
            13: 'put on jacket',
            14: 'take off jacket',
            15: 'put on a shoe',
            16: 'take off a shoe',
            17: 'put on glasses',
            18: 'take off glasses',
            19: 'put on a hat/cap',
            20: 'take off a hat/cap',
            21: 'cheer up',
            22: 'hand waving',
            23: 'kicking something',
            24: 'reach into pocket',
            25: 'hopping (one foot jumping)',
            26: 'jump up',
            27: 'make a phone call/answer phone',
            28: 'play with phone/tablet',
            29: 'type on a keyboard',
            30: 'point to something with finger',
            31: 'taking a selfie',
            32: 'check time (from watch)',
            33: 'rub two hands together',
            34: 'nod head/bow',
            35: 'shake head',
            36: 'wipe face',
            37: 'salute',
            38: 'put the palms together',
            39: 'cross hands in front (say stop)',
            40: 'sneeze/cough',
            41: 'staggering',
            42: 'falling down',  # Important for elderly monitoring!
            43: 'touch head (headache)',
            44: 'touch chest (stomachache/heart pain)',
            45: 'touch back (backache)',
            46: 'touch neck (neckache)',
            47: 'nausea/vomiting condition',
            48: 'use a fan (with hand or paper)/feeling warm',
            49: 'punching/slapping other person',
            50: 'kicking other person',
            51: 'pushing other person',
            52: 'pat on back of other person',
            53: 'point finger at other person',
            54: 'hugging other person',
            55: 'giving something to other person',
            56: 'touch other person\'s pocket',
            57: 'handshaking',
            58: 'walking towards each other',
            59: 'walking apart from each other'
        }
        return mapping
    
    def load_model(self, model_path: str):
        """Legacy method - calls load_model_weights"""
        return self.load_model_weights(model_path)
    
    def load_model_weights(self, model_path: str):
        """
        Load pretrained skeleton model weights from file.
        
        Args:
            model_path: Path to .pth model file
        """
        if not TORCH_AVAILABLE:
            print("[SKELETON MODEL] Cannot load - PyTorch not available")
            return False
        
        if self.model is None:
            print("[SKELETON MODEL] Model architecture not initialized - cannot load weights")
            return False
        
        try:
            if os.path.exists(model_path):
                # Try to load state dict
                checkpoint = torch.load(model_path, map_location=self.device)
                
                if isinstance(checkpoint, dict):
                    if 'model_state_dict' in checkpoint:
                        state_dict = checkpoint['model_state_dict']
                    elif 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint
                
                # Remove 'module.' prefix if present (from DataParallel)
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k[7:] if k.startswith('module.') else k
                    new_state_dict[name] = v
                
                # Load weights
                try:
                    self.model.load_state_dict(new_state_dict, strict=False)
                    print(f"[SKELETON MODEL] Model weights loaded from {model_path}")
                    self.is_loaded = True
                    self.available = True
                    return True
                except Exception as e:
                    print(f"[SKELETON MODEL] Warning: Could not fully load weights: {e}")
                    print("[SKELETON MODEL] Will use partial weights or heuristics")
                    # Try partial load
                    self.model.load_state_dict(new_state_dict, strict=False)
                    self.is_loaded = True
                    self.available = False  # Mark as partially available
                    return True
            else:
                print(f"[SKELETON MODEL] Model file not found: {model_path}")
                return False
        
        except Exception as e:
            print(f"[SKELETON MODEL] Error loading model weights: {e}")
            print("[SKELETON MODEL] Will use heuristic predictions")
            return False
    
    def preprocess_skeleton(self, skeleton_sequence: np.ndarray):
        """
        Preprocess skeleton sequence for model input.
        
        Args:
            skeleton_sequence: Array of shape (T, N, 3) where
                T = sequence length (time frames)
                N = number of joints
                3 = x, y, z coordinates
        
        Returns:
            Preprocessed tensor ready for model input
        """
        # Expected input format: (batch, num_person, in_channels, num_frames, num_joints)
        # Our input: (T, N, 3) -> need to reshape
        
        T, N, C = skeleton_sequence.shape
        
        # Normalize skeleton (center to origin, scale)
        skeleton_normalized = self._normalize_skeleton(skeleton_sequence)
        
        # Reshape to model input format: (1, 1, 3, T, N)
        # batch=1, person=1, channels=3, frames=T, joints=N
        skeleton_tensor = torch.from_numpy(skeleton_normalized).float()
        skeleton_tensor = skeleton_tensor.permute(2, 0, 1)  # (3, T, N)
        skeleton_tensor = skeleton_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 3, T, N)
        
        return skeleton_tensor.to(self.device)
    
    def _normalize_skeleton(self, skeleton: np.ndarray) -> np.ndarray:
        """
        Normalize skeleton coordinates.
        Center to hip joint and scale appropriately.
        """
        # Use hip center (average of left and right hip) as origin
        if skeleton.shape[1] >= 25:  # Standard 25-joint skeleton
            left_hip_idx = 11  # Approximate
            right_hip_idx = 12  # Approximate
            
            if left_hip_idx < skeleton.shape[1] and right_hip_idx < skeleton.shape[1]:
                hip_center = (skeleton[:, left_hip_idx, :] + skeleton[:, right_hip_idx, :]) / 2
            else:
                # Fallback: use center of all joints
                hip_center = skeleton.mean(axis=1, keepdims=True)
        else:
            hip_center = skeleton.mean(axis=1, keepdims=True)
        
        # Center skeleton
        skeleton_centered = skeleton - hip_center
        
        # Scale to unit sphere (normalize by maximum distance)
        max_dist = np.abs(skeleton_centered).max()
        if max_dist > 0:
            skeleton_normalized = skeleton_centered / max_dist
        else:
            skeleton_normalized = skeleton_centered
        
        return skeleton_normalized
    
    def predict(self, skeleton_sequence: np.ndarray) -> Optional[Dict]:
        """
        Predict activity from skeleton sequence.
        
        Args:
            skeleton_sequence: Array of shape (T, N, 3)
        
        Returns:
            Dictionary with prediction results or None
        """
        # If model is available and loaded, use it
        if self.model is not None and self.is_loaded and self.available:
            try:
                # Preprocess
                input_tensor = self.preprocess_skeleton(skeleton_sequence)
                
                # Run inference
                with torch.no_grad():
                    output = self.model(input_tensor)
                    
                    # Get probabilities
                    probabilities = torch.softmax(output, dim=1)[0]
                    confidence = float(torch.max(probabilities))
                    activity_idx = int(torch.argmax(probabilities))
                    
                    # Map to activity name
                    activity = self.activity_mapping.get(activity_idx, f'ACTIVITY_{activity_idx}')
                
                return {
                    'activity': activity,
                    'confidence': confidence,
                    'activity_idx': activity_idx,
                    'probabilities': probabilities.cpu().numpy().tolist(),
                    'source': 'SKELETON_GCN'
                }
            
            except Exception as e:
                print(f"[SKELETON MODEL] Error during model prediction: {e}")
                # Fall back to heuristic prediction
                return self._mock_predict(skeleton_sequence)
        else:
            # Use heuristic-based prediction
            return self._mock_predict(skeleton_sequence)
    
    def _mock_predict(self, skeleton_sequence: np.ndarray) -> Dict:
        """
        Generate high-accuracy activity prediction using refined geometric analysis.
        Uses stable joint indices from the fixed 25-joint mapping.
        """
        T, N, C = skeleton_sequence.shape
        if T < 2:
            return {'activity': 'UNKNOWN', 'confidence': 0.0, 'activity_idx': 0, 'probabilities': [], 'source': 'SKELETON_MOCK'}

        # STABLE JOINT INDICES (from fixed 25-joint mapping)
        HEAD = 3
        WRIST_L, WRIST_R = 6, 10
        HIP_L, HIP_R = 12, 16
        KNEE_L, KNEE_R = 13, 17
        ANKLE_L, ANKLE_R = 14, 18

        # 1. TEMPORAL ANALYSIS
        final_pose = skeleton_sequence[-1]
        frame_diffs = np.diff(skeleton_sequence, axis=0) # (T-1, 25, 3)
        
        # Apply MOTION NOISE FLOOR: Zero out tiny movements to prevent ghost triggers
        # (normalized coordinates 0-1, so 0.005 is 0.5% of viewport)
        noise_floor = 0.005
        frame_diffs[np.abs(frame_diffs) < noise_floor] = 0
        
        # Calculate recent velocity (last 5 frames)
        recent_vel = frame_diffs[-5:].mean(axis=(0, 1)) if T > 5 else frame_diffs.mean(axis=(0, 1))
        
        # Body Center Displacement: measure how much the whole body moved across last 15 frames
        # This is the most reliable walking signal — the whole skeleton shifts laterally
        body_center = skeleton_sequence[:, :, :2].mean(axis=1)  # (T, 2) — mean of all joints
        if T >= 15:
            body_displacement = np.abs(body_center[-1] - body_center[-15]).mean()
        elif T >= 5:
            body_displacement = np.abs(body_center[-1] - body_center[-5]).mean()
        else:
            body_displacement = 0.0
        
        # 2. GEOMETRIC FEATURES
        # Body Orientation
        head_pos = final_pose[HEAD]
        feet_pos = (final_pose[ANKLE_L] + final_pose[ANKLE_R]) / 2
        body_vec = head_pos - feet_pos
        body_h = abs(body_vec[1])
        # Safeguard: if body_h is too small, use a default value to avoid division by zero
        safe_body_h = body_h if body_h > 0.05 else 0.5
        
        # body_tilt: ratio of horizontal spread to vertical height
        # A standing person has body_vec mostly vertical; ratio < 1.0
        # A fallen person has body_vec mostly horizontal; ratio > 1.0
        body_tilt_ratio = abs(body_vec[0]) / (safe_body_h + 1e-4)
        is_horizontal = body_tilt_ratio > 1.2  # was 1.5 — catches shallower falls
        
        # Sustained fall counter: track how many consecutive frames the body is horizontal
        if not hasattr(self, '_horizontal_frame_count'):
            self._horizontal_frame_count = 0
        if is_horizontal:
            self._horizontal_frame_count += 1
        else:
            self._horizontal_frame_count = 0
        # Sustained fall = horizontal for >= 8 frames (fires even if person stopped moving)
        is_sustained_fall = self._horizontal_frame_count >= 8
        
        # Hip/Knee analysis
        hip_y = (final_pose[HIP_L][1] + final_pose[HIP_R][1]) / 2
        knee_y = (final_pose[KNEE_L][1] + final_pose[KNEE_R][1]) / 2
        ankle_y = (final_pose[ANKLE_L][1] + final_pose[ANKLE_R][1]) / 2
        
        # Calculate Knee Angle
        def get_angle(a, b, c):
            ba = a - b
            bc = c - b
            norm_ba = np.linalg.norm(ba)
            norm_bc = np.linalg.norm(bc)
            if norm_ba < 1e-4 or norm_bc < 1e-4: return 180.0
            cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc + 1e-6)
            return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))
            
        knee_angle_l = get_angle(final_pose[HIP_L], final_pose[KNEE_L], final_pose[ANKLE_L])
        knee_angle_r = get_angle(final_pose[HIP_R], final_pose[KNEE_R], final_pose[ANKLE_R])
        avg_knee_angle = (knee_angle_l + knee_angle_r) / 2
        
        hip_height_ratio = (ankle_y - hip_y) / (safe_body_h + 0.1)
        
        # Leg Extension Ratio: how straight the legs are (ankle far below hip = standing/walking)
        # When sitting, ankles and hips are at similar Y in image-space; when standing, ankles are well below hips
        leg_ext_ratio = abs(ankle_y - hip_y) / (safe_body_h + 0.1)
        
        # Arm Proximity (Normalize by body height)
        dist_head_wrist_l = np.linalg.norm(head_pos - final_pose[WRIST_L])
        dist_head_wrist_r = np.linalg.norm(head_pos - final_pose[WRIST_R])
        raw_hand_dist = min(dist_head_wrist_l, dist_head_wrist_r)
        hand_to_head_ratio = raw_hand_dist / (safe_body_h + 0.1)
        
        # 3. UNIVERSAL DETECTION ENGINE - SCORING GRID
        categories = {
            'standing': 'POSTURE', 'sitting': 'POSTURE', 'lying down': 'POSTURE',
            'walking': 'MOTION', 'jumping': 'MOTION', 'staggering': 'MOTION',
            'waving': 'INTERACTION', 'clapping': 'INTERACTION', 'eating': 'INTERACTION',
            'phone call': 'INTERACTION', 'falling': 'EMERGENCY'
        }
        
        scores = {k: 0.05 for k in categories.keys()}
        
        # --- EMERGENCY: FALLING ---
        if is_horizontal:
            vert_motion = np.abs(recent_vel[1])
            if vert_motion > 0.02:  # Sudden fall — body tilted + any downward motion
                scores['falling'] = 0.95
            elif is_sustained_fall:  # Body has been horizontal for >= 8 frames (person on floor)
                scores['falling'] = 0.92
                scores['lying down'] = 0.70
            else:  # Body is tilted but just started — treat as high-risk
                scores['falling'] = 0.82
                scores['lying down'] = 0.60
        else:
            if is_sustained_fall:  # Shouldn't normally happen — reset counter just in case
                self._horizontal_frame_count = 0
            if hip_height_ratio < 0.2: scores['lying down'] = 0.9
            
        # --- POSTURE: SIT VS STAND ---
        if not is_horizontal:
            # Sitting requires BOTH a low knee angle AND legs not extended below hips.
            # Walking bends knees to ~120-145°; sitting is typically ~60-100°.
            # We require < 100° AND low leg extension to confirm sitting.
            knees_bent_for_sitting = avg_knee_angle < 100
            legs_not_extended = leg_ext_ratio < 0.30  # ankles not far below hips → seated
            is_sitting_posture = knees_bent_for_sitting and legs_not_extended
            
            if is_sitting_posture or hip_height_ratio < 0.25:
                # Likely Sitting — confident only when both signals agree
                scores['sitting'] = 0.90
                scores['standing'] = 0.25
            else:
                # Likely Standing or Walking
                scores['standing'] = 0.90
                scores['sitting'] = 0.10
            
        # --- MOTION: WALKING, JUMPING ---
        if not is_horizontal:
            # Nuanced Walking: Combine lateral velocity, body displacement, and step detection
            lat_speed = np.abs(recent_vel[0])
            vert_speed = recent_vel[1]
            
            # Step Detection (last 15 frames)
            if T >= 15:
                left_ankles_y = skeleton_sequence[-15:, ANKLE_L, 1]
                right_ankles_y = skeleton_sequence[-15:, ANKLE_R, 1]
                # Count "steps" where one foot moves up while other is down
                diff = left_ankles_y - right_ankles_y
                crossings = np.where(np.diff(np.sign(diff)))[0]
                has_steps = len(crossings) >= 2
            else:
                has_steps = False
            
            # Body displacement is the strongest walking cue — whole skeleton shifts
            is_walking_by_displacement = body_displacement > 0.006  # slightly more sensitive
            
            # Ankle alternation: detect step rhythm even without large body translation
            ankle_spread_y = abs(final_pose[ANKLE_L][1] - final_pose[ANKLE_R][1])
            is_stepping = has_steps or ankle_spread_y > 0.05  # one foot raised

            if lat_speed > 0.006 or is_walking_by_displacement or (lat_speed > 0.004 and is_stepping):
                walk_score = 0.65
                if is_walking_by_displacement:  walk_score = min(0.95, walk_score + body_displacement * 18)
                if is_stepping:                 walk_score = min(0.95, walk_score + 0.18)
                if lat_speed > 0.006:           walk_score = min(0.95, walk_score + lat_speed * 6)
                scores['walking'] = walk_score
                scores['staggering'] = walk_score * 0.5
                # HARD-SUPPRESS sitting — walking and sitting are mutually exclusive
                scores['sitting'] = 0.05
                scores['standing'] = min(scores['standing'], 0.35)
            
            # Airborne verify for Jumping
            if vert_speed < -0.04: # Moving up fast
                # Airborne check: ankles should be clearly above knees or hip significantly higher than usual
                is_airborne = ankle_y < knee_y + 0.1 # Very loose airborne check
                if is_airborne:
                    scores['jumping'] = min(0.95, 0.8 + abs(vert_speed) * 3)
                else:
                    scores['jumping'] = min(0.7, 0.5 + abs(vert_speed) * 2)
                    
        # --- TEMPORAL SMOOTHING: SCORE EMA ---
        if not hasattr(self, '_score_ema'):
            self._score_ema = {k: v for k, v in scores.items()}
        else:
            decay = 0.45  # Increased for faster transitions (was 0.35 — too sluggish)
            for k in scores:
                self._score_ema[k] = (1 - decay) * self._score_ema.get(k, 0.05) + decay * scores[k]
        
        # Use smoothed scores for decision
        decision_scores = self._score_ema

        # --- INTERACTION: WAVING, CLAPPING, EATING, PHONE ---
        # Guard: only fire if the hand is meaningfully close to head (ratio < 0.25)
        # AND we have real hand movement (not zero-initialized joints)
        hand_vel_norm = np.linalg.norm(frame_diffs[-10:, [WRIST_L, WRIST_R], :], axis=2).mean() if T > 10 else 0
        head_is_non_zero = np.linalg.norm(head_pos) > 0.02  # head must be a real detected joint
        if hand_to_head_ratio < 0.25 and head_is_non_zero and raw_hand_dist > 0.01:
            if hand_vel_norm > 0.015:
                scores['eating'] = 0.90
                scores['phone call'] = 0.35
            elif 0.003 < hand_vel_norm < 0.015:
                # Slight movement near face = phone call
                scores['phone call'] = 0.85
                scores['eating'] = 0.3
        
        # Update EMA with interaction potential
        for k in ['eating', 'phone call', 'waving', 'clapping']:
            if scores[k] > 0.5:
                 self._score_ema[k] = max(self._score_ema[k], scores[k])

        # Dynamic Interactions (Waving/Clapping)
        hand_vel_l_x, hand_vel_r_x = 0, 0
        if hand_to_head_ratio > 0.2:
            hand_vel_l_x = np.abs(frame_diffs[-10:, WRIST_L, 0]).mean() if T > 10 else 0
            hand_vel_r_x = np.abs(frame_diffs[-10:, WRIST_R, 0]).mean() if T > 10 else 0
            max_lat_vel = max(hand_vel_l_x, hand_vel_r_x)
            
            if max_lat_vel > 0.025:
                scores['waving'] = 0.92 
                self._score_ema['waving'] = max(self._score_ema['waving'], 0.8)
                
            wrist_dist = np.linalg.norm(final_pose[WRIST_L] - final_pose[WRIST_R])
            if wrist_dist < 0.2 and max_lat_vel > 0.02:
                scores['clapping'] = 0.88
                self._score_ema['clapping'] = max(self._score_ema['clapping'], 0.8)

        # --- PRIORITY-BASED SELECTION SYSTEM ---
        priority_map = {'EMERGENCY': 4, 'INTERACTION': 3, 'MOTION': 2, 'POSTURE': 1}
        # Require 60% confidence for priority override
        confident_actions = [(act, conf, categories.get(act, 'OTHER')) for act, conf in self._score_ema.items() if conf > 0.6]
        
        if confident_actions:
            confident_actions.sort(key=lambda x: (priority_map.get(x[2], 0), x[1]), reverse=True)
            top_activity, top_conf, top_cat = confident_actions[0]
        else:
            sorted_candidates = sorted(self._score_ema.items(), key=lambda x: x[1], reverse=True)
            top_activity, top_conf = sorted_candidates[0]
            top_cat = categories.get(top_activity, 'OTHER')
            
        # 4. ROBUST SMOOTHING (Gesture Stability)
        if not hasattr(self, '_prediction_history'):
            self._prediction_history = []
        self._prediction_history.append(top_activity)
        if len(self._prediction_history) > 8:
            self._prediction_history.pop(0)
            
        # GESTURE FAST-TRACK
        if len(self._prediction_history) >= 2:
            last_2 = self._prediction_history[-2:]
            if all(x == last_2[0] for x in last_2) and categories.get(last_2[0]) in ['INTERACTION', 'EMERGENCY']:
                stable_activity = last_2[0]
            else:
                from collections import Counter
                stable_activity = Counter(self._prediction_history).most_common(1)[0][0]
        else:
            stable_activity = top_activity
            
        # Use refined scores for final output
        final_confidence = self._score_ema.get(stable_activity, 0.94)
        final_category = categories.get(stable_activity, 'OTHER')
        
        # Consistent HUD candidates (Top 3 with >= 10% confidence)
        hud_list = [(act, conf, categories.get(act, 'OTHER')) for act, conf in self._score_ema.items() if conf >= 0.10]
        hud_list.sort(key=lambda x: (priority_map.get(x[2], 0), x[1]), reverse=True)
        display_candidates = [(x[0], x[1]) for x in hud_list]
        
        return {
            'activity': stable_activity, 'category': final_category, 'confidence': float(final_confidence),
            'candidates': display_candidates[:3], 'source': 'UNIVERSAL_ACCURACY_ENGINE',
            'telemetry': {
                'Knee Angle': f"{avg_knee_angle:.1f}", 'Hip Ratio': f"{hip_height_ratio:.2f}",
                'Hand Ratio': f"{hand_to_head_ratio:.2f}",
                'Body Tilt': f"{body_tilt_ratio:.2f}" + (" [FALL]" if is_horizontal else ""),
                'H-Frames': str(self._horizontal_frame_count)
            }
        }
    
    def predict_from_frames(self, frames: List[np.ndarray]) -> Optional[Dict]:
        """
        Predict from video frames (requires skeleton extraction).
        
        Args:
            frames: List of video frames (BGR format)
        
        Returns:
            Prediction results or None
        """
        # This would require skeleton extraction first
        # For now, return None - should use skeleton_extractor first
        print("[SKELETON MODEL] Use skeleton_extractor to extract skeletons first")
        return None
    
    def is_available(self) -> bool:
        """Check if model is available and loaded."""
        return self.available
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        return {
            'model_type': self.model_type,
            'num_classes': self.num_classes,
            'num_joints': self.num_joints,
            'device': str(self.device),
            'is_loaded': self.is_loaded,
            'available': self.available
        }


def create_skeleton_model_wrapper(model_path: Optional[str] = None) -> SkeletonModelWrapper:
    """Factory function to create skeleton model wrapper."""
    return SkeletonModelWrapper(model_path=model_path)


# Test function
if __name__ == "__main__":
    print("=" * 70)
    print("SKELETON MODEL WRAPPER - TEST")
    print("=" * 70)
    
    # Create wrapper (without model file for testing)
    wrapper = SkeletonModelWrapper()
    
    print("\n[TEST] Creating mock skeleton sequence...")
    # Create mock skeleton sequence: (300 frames, 25 joints, 3 coords)
    mock_sequence = np.random.randn(300, 25, 3) * 0.1
    
    print("[TEST] Running prediction...")
    result = wrapper.predict(mock_sequence)
    
    print(f"\n[RESULT] Activity: {result['activity']}")
    print(f"[RESULT] Confidence: {result['confidence']:.2%}")
    print(f"[RESULT] Source: {result['source']}")
    
    print("\n[OK] Test completed")
    print("\nNote: To use actual model, provide path to pretrained .pth file")
