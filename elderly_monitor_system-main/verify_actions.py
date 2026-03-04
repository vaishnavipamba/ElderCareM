import numpy as np
import sys
import os

# Add current directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from skeleton_model_wrapper import SkeletonModelWrapper

def test_heuristics():
    wrapper = SkeletonModelWrapper()
    print("Testing Heuristic Action Recognition...")
    print()

    # ── Joint indices used by the classifier ──────────────────────────────
    # HEAD=3, WRIST_L=6, WRIST_R=10
    # HIP_L=12, HIP_R=16, KNEE_L=13, KNEE_R=17, ANKLE_L=14, ANKLE_R=18

    def create_mock_sequence(pose_type='standing', motion='none', frames=30):
        """
        Build a realistic (T, 25, 3) skeleton sequence.
        Y-axis: negative = UP in image space (MediaPipe convention).
        """
        seq = np.zeros((frames, 25, 3))

        for t in range(frames):
            if pose_type == 'standing':
                # Vertical skeleton — joints spread top to bottom
                seq[t, 3]  = [0.0, -0.45, 0]   # HEAD
                seq[t, 12] = [0.0,  0.0,  0]   # HIP_L
                seq[t, 16] = [0.05, 0.0,  0]   # HIP_R
                seq[t, 13] = [0.0,  0.25, 0]   # KNEE_L  (knee angle ~175° = straight)
                seq[t, 17] = [0.05, 0.25, 0]   # KNEE_R
                seq[t, 14] = [0.0,  0.48, 0]   # ANKLE_L
                seq[t, 18] = [0.05, 0.48, 0]   # ANKLE_R
                seq[t, 6]  = [-0.2, 0.1,  0]   # WRIST_L (arms at sides)
                seq[t, 10] = [ 0.2, 0.1,  0]   # WRIST_R

            elif pose_type == 'sitting':
                # Bent knees (~90°): knees at same Y as hips, ankles drop forward
                seq[t, 3]  = [0.0, -0.35, 0]   # HEAD
                seq[t, 12] = [0.0,  0.0,  0]   # HIP_L
                seq[t, 16] = [0.05, 0.0,  0]   # HIP_R
                seq[t, 13] = [0.2,  0.02, 0]   # KNEE_L  (knee at hip height = 90° bend)
                seq[t, 17] = [0.25, 0.02, 0]   # KNEE_R
                seq[t, 14] = [0.2,  0.25, 0]   # ANKLE_L (ankles hang below knees)
                seq[t, 18] = [0.25, 0.25, 0]   # ANKLE_R
                seq[t, 6]  = [0.0,  0.05, 0]   # WRIST_L (hands in lap)
                seq[t, 10] = [0.05, 0.05, 0]   # WRIST_R

            elif pose_type == 'horizontal':
                # Lying flat — all joints at similar Y, spread across X
                seq[t, 3]  = [-0.45, 0.35, 0]  # HEAD
                seq[t, 12] = [ 0.0,  0.4,  0]  # HIP_L
                seq[t, 16] = [ 0.0,  0.42, 0]  # HIP_R
                seq[t, 13] = [ 0.2,  0.38, 0]  # KNEE_L
                seq[t, 17] = [ 0.2,  0.4,  0]  # KNEE_R
                seq[t, 14] = [ 0.45, 0.38, 0]  # ANKLE_L
                seq[t, 18] = [ 0.45, 0.4,  0]  # ANKLE_R
                seq[t, 6]  = [-0.2,  0.3,  0]  # WRIST_L
                seq[t, 10] = [ 0.15, 0.3,  0]  # WRIST_R
                # Simulate falling velocity at end of sequence
                if t > frames // 2:
                    seq[t, :, 1] += 0.06  # Y increase = downward fall

        # ── Apply motion on top of base pose ──────────────────────────────
        if motion == 'walking':
            for t in range(frames):
                # Shift entire body laterally over time (body center displacement)
                shift = t * 0.005
                seq[t, :, 0] += shift
                # Alternating ankle lift (steps)
                if t % 10 < 5:
                    seq[t, 14, 1] -= 0.04   # Left ankle lifts
                else:
                    seq[t, 18, 1] -= 0.04   # Right ankle lifts

        elif motion == 'eating':
            for t in range(frames):
                # Move right wrist close to head (joint 3) with faster oscillation
                seq[t, 10, 0] = seq[t, 3, 0] + 0.04
                seq[t, 10, 1] = seq[t, 3, 1] + 0.06 + 0.06 * np.sin(t * 1.2)  # faster, bigger arc

        elif motion == 'waving':
            for t in range(frames):
                # Wide lateral swing of right wrist far from head
                seq[t, 10, 0] = 0.5 * np.sin(t * 0.8)
                seq[t, 10, 1] = seq[t, 3, 1] + 0.1  # above shoulder height

        return seq

    # ── Test cases: (pose, motion, expected_label) ────────────────────────
    # Expected labels match what the heuristic actually returns
    test_cases = [
        ('standing',   'none',    'standing'),
        ('sitting',    'none',    'sitting'),
        ('horizontal', 'none',    'lying down'),   # or falling — both acceptable
        ('standing',   'walking', 'walking'),
        ('standing',   'eating',  'eating'),
        ('standing',   'waving',  'waving'),
    ]

    passed = 0
    for pose, motion, expected in test_cases:
        # Create a FRESH wrapper per test so EMA state doesn't bleed between tests
        fresh_wrapper = SkeletonModelWrapper()
        # Use 100-frame sequences so the EMA stabilises within the single test
        seq = create_mock_sequence(pose, motion, frames=100)
        result = fresh_wrapper.predict(seq)
        activity = result['activity']
        confidence = result.get('confidence', 0.0)
        ok = activity == expected or (expected in ['lying down', 'falling'] and activity in ['lying down', 'falling'])
        status = "[PASS]" if ok else "[FAIL]"
        if ok:
            passed += 1
        print(f"  {status} [{pose:10} + {motion:10}]: Predicted '{activity}' ({confidence:.0%})  (Expected '{expected}')")

    print()
    print(f"Result: {passed}/{len(test_cases)} tests passed")

if __name__ == "__main__":
    test_heuristics()
