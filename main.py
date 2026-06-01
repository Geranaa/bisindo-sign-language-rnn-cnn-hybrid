# Main Class untuk menjalankan aplikasi PyQt5 yang menampilkan hasil prediksi bahasa isyarat dari model yang telah dilatih.
import sys
from PyQt5.QtWidgets import QApplication
from src.ui import SignLanguageApp


def main():
    app = QApplication(sys.argv)
    window = SignLanguageApp()
    window.show()
    window.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
