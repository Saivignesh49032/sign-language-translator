import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Holistic model once
mp_holistic = mp.solutions.holistic.Holistic(
    static_image_mode=False, model_complexity=1,
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)

# Constants
LEFT_SHOULDER = 11; RIGHT_SHOULDER = 12
NUM_POSE = 33; NUM_HAND = 21
NUM_KEYPOINTS_GCAR = NUM_POSE + 2 * NUM_HAND # 75
EXPECTED_FEATURES = NUM_KEYPOINTS_GCAR * 3 # 225

def normalize_scale_keypoints_gcar(keypoints_frame):
    """ Normalizes and scales pose+hand keypoints (225 features). """
    if not isinstance(keypoints_frame, np.ndarray) or keypoints_frame.ndim != 1 or keypoints_frame.shape[0] != EXPECTED_FEATURES:
        return np.zeros(EXPECTED_FEATURES, dtype=np.float32)
    keypoints_frame = keypoints_frame.astype(np.float32)
    try:
        reshaped = keypoints_frame.reshape(NUM_KEYPOINTS_GCAR, 3)
    except ValueError: return np.zeros(EXPECTED_FEATURES, dtype=np.float32)

    pose_kpts = reshaped[:NUM_POSE]
    ls, rs = pose_kpts[LEFT_SHOULDER], pose_kpts[RIGHT_SHOULDER]
    # Check if shoulders detected (use x,y coordinates)
    if np.sum(np.abs(ls[:2])) < 1e-6 or np.sum(np.abs(rs[:2])) < 1e-6:
        return np.zeros(EXPECTED_FEATURES, dtype=np.float32)

    midpoint = (ls + rs) / 2.0
    centered = reshaped - midpoint
    width = np.linalg.norm(ls[:2] - rs[:2]) # Scale based on L2 distance of x,y
    if width < 1e-4: return np.zeros(EXPECTED_FEATURES, dtype=np.float32)

    scaled = centered / width
    return scaled.flatten().astype(np.float32)

def extract_keypoints_from_frame(image):
    """ Extracts, normalizes, and scales pose+hand keypoints (225 features) from a frame. """
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB); image_rgb.flags.writeable = False
    results = mp_holistic.process(image_rgb); image_rgb.flags.writeable = True

    pose = np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark]).flatten() if results.pose_landmarks else np.zeros(NUM_POSE * 3)
    left_hand = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(NUM_HAND * 3)
    right_hand = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(NUM_HAND * 3)
    raw_keypoints = np.concatenate([pose, left_hand, right_hand]).astype(np.float32)
    return normalize_scale_keypoints_gcar(raw_keypoints) # Apply normalization here

def extract_keypoints(video_path, num_frames=32):
    """ Extracts sequence of NORMALIZED/SCALED keypoints (pose+hands) for GRU (32 frames). """
    cap = cv2.VideoCapture(video_path); all_kpts = []
    target_frames = num_frames

    while len(all_kpts) < target_frames:
        ret, frame = cap.read();
        if not ret: break
        all_kpts.append(extract_keypoints_from_frame(frame)) # Already normalized
    cap.release()

    final_sequence = np.array(all_kpts, dtype=np.float32)
    # Handle empty video or consistent failure
    if final_sequence.shape[0] == 0:
        return np.zeros((target_frames, EXPECTED_FEATURES), dtype=np.float32)

    # Pad if sequence is shorter
    if final_sequence.shape[0] < target_frames:
        padding = np.zeros((target_frames - final_sequence.shape[0], EXPECTED_FEATURES), dtype=np.float32)
        final_sequence = np.vstack((final_sequence, padding))

    # Ensure exactly target_frames
    return final_sequence[:target_frames]

# Not needed by GRU, but keep for potential compatibility
def compute_motion_vectors(keypoint_sequence):
    if not isinstance(keypoint_sequence, np.ndarray) or keypoint_sequence.ndim != 2: return np.zeros_like(keypoint_sequence)
    if keypoint_sequence.shape[0] < 2: return np.zeros_like(keypoint_sequence)
    keypoint_sequence = keypoint_sequence.astype(np.float32)
    motion_vectors = np.diff(keypoint_sequence, axis=0)
    first_frame_motion = np.zeros_like(motion_vectors[0])
    return np.vstack([first_frame_motion, motion_vectors]).astype(keypoint_sequence.dtype)