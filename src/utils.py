# Ekstrak keypoint dari hasil MediaPipe Holistic dan normalisasi data.
import numpy as np
from src.config import NUM_KEYPOINTS_HOLISTIC, NUM_KEYPOINTS_FLATTENED


def extract_holistic_keypoints(results):
    all_keypoints = np.zeros(NUM_KEYPOINTS_FLATTENED)
    if results.pose_landmarks:
        pose_landmarks = np.array(
            [[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]
        ).flatten()
        all_keypoints[: len(pose_landmarks)] = pose_landmarks
    if results.left_hand_landmarks:
        left_hand_landmarks = np.array(
            [
                [res.x, res.y, res.z]
                for res in results.left_hand_landmarks.landmark
            ]
        ).flatten()
        start_idx = 33 * 3
        all_keypoints[start_idx : start_idx + len(left_hand_landmarks)] = (
            left_hand_landmarks
        )
    if results.right_hand_landmarks:
        right_hand_landmarks = np.array(
            [
                [res.x, res.y, res.z]
                for res in results.right_hand_landmarks.landmark
            ]
        ).flatten()
        start_idx = 33 * 3 + 21 * 3
        all_keypoints[start_idx : start_idx + len(right_hand_landmarks)] = (
            right_hand_landmarks
        )
    return all_keypoints


def normalize_keypoints(sequence_data):
    pose_coords = sequence_data[:, : 33 * 3]
    if pose_coords.shape[0] > 0 and not np.all(pose_coords == 0):
        centroid = np.mean(pose_coords.reshape(-1, 33, 3)[:, :11, :2], axis=1)
        centroid_expanded = np.tile(
            centroid[:, np.newaxis, :], (1, NUM_KEYPOINTS_HOLISTIC, 1)
        ).reshape(-1, NUM_KEYPOINTS_HOLISTIC * 2)
    else:
        centroid_expanded = np.zeros(
            (sequence_data.shape[0], NUM_KEYPOINTS_HOLISTIC * 2)
        )

    normalized_seq = np.copy(sequence_data)
    normalized_seq[:, : NUM_KEYPOINTS_HOLISTIC * 2] -= centroid_expanded
    max_val = np.max(np.abs(normalized_seq))
    if max_val > 0:
        normalized_seq /= max_val
    return normalized_seq
