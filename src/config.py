# Konfigurasi untuk model, jalur penyimpanan, dan parameter lainnya yang digunakan dalam proyek ini.
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best-model.keras")
LABELS_SAVE_PATH = os.path.join(BASE_DIR, "config", "label_map_holistic.json")

NUM_KEYPOINTS_HOLISTIC = 75
NUM_KEYPOINTS_FLATTENED = NUM_KEYPOINTS_HOLISTIC * 3
MAX_SEQUENCE_LENGTH = 60
PREDICTION_THRESHOLD = 0.4
