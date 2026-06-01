# Memuat model Keras, memproses frame video, dan mengelola sequense dan mengembalikan prediksi label dan akurasi untuk setiap frame yang diproses.
import json
import numpy as np
import tensorflow as tf
import mediapipe as mp
from src.config import MODEL_PATH, LABELS_SAVE_PATH, MAX_SEQUENCE_LENGTH
from src.utils import extract_holistic_keypoints, normalize_keypoints


class SignLanguageModel:
    def __init__(self):
        self.model = self._load_model()
        self.index_to_label = self._load_labels()
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.sequence = []

    def _load_model(self):
        try:
            return tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            raise RuntimeError(f"Error saat memuat model Keras: {e}")

    def _load_labels(self):
        with open(LABELS_SAVE_PATH, "r") as f:
            label_to_index = json.load(f)
        return {int(idx): name for name, idx in label_to_index.items()}

    def process_frame(self, image_rgb):
        results = self.holistic.process(image_rgb)
        keypoints = extract_holistic_keypoints(results)

        self.sequence.append(keypoints)
        self.sequence = self.sequence[-MAX_SEQUENCE_LENGTH:]

        return results

    def predict(self):
        if len(self.sequence) < MAX_SEQUENCE_LENGTH:
            return None, 0.0

        processed_sequence = np.expand_dims(
            normalize_keypoints(np.array(self.sequence)), axis=0
        )
        res = self.model.predict(processed_sequence, verbose=0)[0]
        predicted_class_index = np.argmax(res)

        accuracy = res[predicted_class_index]
        predicted_label = self.index_to_label[predicted_class_index]

        return predicted_label, accuracy

    def close(self):
        self.holistic.close()
