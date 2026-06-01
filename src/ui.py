# Tampilan UI.
import cv2
import mediapipe as mp
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QTextEdit
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt, QElapsedTimer
from src.config import PREDICTION_THRESHOLD
from src.model_worker import SignLanguageModel


class SignLanguageApp(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()

        # Inisialisasi Model & Kamera
        self.engine = SignLanguageModel()
        self.cap = cv2.VideoCapture(0)

        # Logika teks/kalimat
        self.sentence = []
        self.translation_updated = False
        self.last_prediction_time = QElapsedTimer()
        self.last_prediction_time.start()

        # Timer internal untuk refresh frame
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def init_ui(self):
        self.setWindowTitle(
            "Real-time Sign Language Recognition by Silvester Sebastian Gerana"
        )
        self.setGeometry(100, 100, 800, 600)

        self.layout = QVBoxLayout()

        self.camera_label = QLabel()
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.layout.addWidget(self.camera_label)

        self.translation_text_edit = QTextEdit()
        self.translation_text_edit.setReadOnly(True)
        self.translation_text_edit.setMinimumHeight(100)
        self.translation_text_edit.setStyleSheet(
            "font-size: 20px; font-weight: bold;"
        )
        self.layout.addWidget(self.translation_text_edit)

        self.setLayout(self.layout)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.timer.stop()
            return

        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Ekstraksi via model engine
        results = self.engine.process_frame(image_rgb)

        # Menggambar Landmark ke Frame
        image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        mp_drawing = mp.solutions.drawing_utils
        mp_holistic = mp.solutions.holistic
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS
        )
        mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )
        mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )

        # Prediksi
        predicted_label, accuracy = self.engine.predict()

        if predicted_label and accuracy > PREDICTION_THRESHOLD:
            if not self.sentence or predicted_label != self.sentence[-1]:
                if len(self.sentence) >= 3:
                    self.sentence = []
                self.sentence.append(predicted_label)
                self.translation_updated = True
                self.last_prediction_time.restart()

        # Reset teks jika idle lebih dari 2 detik
        if (
            self.last_prediction_time.elapsed() > 2000
            and self.translation_updated
        ):
            self.sentence = []
            self.translation_updated = False

        # Update UI Teks
        text_to_display = " ".join(self.sentence)
        if self.sentence and predicted_label:
            text_to_display += f" ({accuracy*100:.2f}%)"
        self.translation_text_edit.setText(text_to_display)

        # Render Frame ke PyQt QLabel
        height, width, _ = image.shape
        bytes_per_line = 3 * width
        q_img = QImage(
            image.data, width, height, bytes_per_line, QImage.Format_RGB888
        ).rgbSwapped()
        self.camera_label.setPixmap(QPixmap.fromImage(q_img))

    def closeEvent(self, event):
        self.cap.release()
        self.engine.close()
        event.accept()
