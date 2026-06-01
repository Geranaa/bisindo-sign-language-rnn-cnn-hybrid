# RANCANG BANGUN APLIKASI PENERJEMAH BAHASA ISYARAT SECARA REALTIME MENGGUNAKAN ALGORITMA HIBRIDA CNN DAN RNN

Repository ini berisi implementasi sistem kecerdasan buatan untuk menerjemahkan Bahasa Isyarat Indonesia (Bisindo) secara langsung melalui kamera (_webcam_). Sistem ini dirancang khusus menggunakan arsitektur hibrida yang menggabungkan efisiensi **MediaPipe Holistic** dan kecerdasan temporal **LSTM (Long Short-Term Memory)**. Untuk menjamin performa visual yang lancar dan bebas dari interupsi (_lag/freeze_) saat demonstrasi real-time, beban komputasi berat dari model AI dipisahkan secara tegas dari Graphical User Interface (GUI) utama menggunakan teknik _multithreading_ (`QThread` PyQt5).

### 🔍 Bagaimana MediaPipe Holistic & LSTM Bekerja di Sistem Ini?

1. **Ekstraksi Fitur Spasial (MediaPipe Holistic):** Sistem tidak mengolah gambar mentah piksel (_raw frames_) dari webcam secara langsung karena akan membebani memori komputer. Sebagai gantinya, **MediaPipe Holistic** bertugas mengekstrak fitur fisik penutur isyarat menjadi koordinat biner (X, Y, Z) berupa matriks numerik secara simultan. Komponen yang dilacak meliputi _Face Landmarks_ (untuk ekspresi wajah), _Pose Landmarks_ (untuk pergerakan lengan dan bahu), serta _Left & Right Hand Landmarks_ (21 titik koordinat detail pada masing-masing jari tangan). Hal ini membuat model AI menjadi sangat ringan dan adaptif terhadap variasi latar belakang ruangan.

2. **Pengenalan Pola Gerakan Berbasis Waktu (LSTM):** Bahasa isyarat adalah sebuah gerakan dinamis yang terikat oleh runtutan waktu (_time-series_), sehingga sebuah kata tidak dapat diprediksi hanya melalui satu foto diam saja. **LSTM (Long Short-Term Memory)**, sebagai varian dari _Recurrent Neural Network_ (RNN), digunakan karena memiliki komponen _Memory Cell_ dan mekanisme _Gating_ (_Forget, Input, dan Output Gate_). Algoritma ini bertugas merekam dan mengingat urutan perubahan posisi koordinat dari 60 _frame_ kamera terakhir secara kronologis, menyaring gangguan gerakan sela (_noise_), lalu melakukan inferensi sekuensial untuk menyimpulkan teks kata isyarat Bisindo yang dimaksud secara akurat dan _real-time_.

## 👨‍💻 Pengembang

- **Nama:** Silvester Sebastian Gerana
- **NIM:** 3202216149
- **Proyek:** Tugas Akhir / Final Project
- **Dosen Pembimbing:** Mariana Syamsudin, S.T., M.T., PhD.
- **Dosen Penguji 1:** Safri Adam, S.Kom., M.Kom.
- **Dosen Penguji 2:** Nurul Fadhillah, S.Pd., M.Ed. TESOL.

## 📂 Struktur Direktori Proyek

Proyek ini mengadopsi standar arsitektur bersih (_clean architecture_) industri, memisahkan logika utama program dari file konfigurasi dan berkas biner model:

```text
bisindo-sign-language-rnn-cnn-hybrid/
│
├── config/                     # Folder berkas konfigurasi non-Python
│   └── label_map_holistic.json # Pemetaan indeks prediksi ke teks kata isyarat
│
├── models/                     # Folder khusus penyimpanan berkas model AI
│   └── best-model.keras        # File bobot biner model hasil pelatihan di Colab
│
├── src/                        # SOURCE CODE UTAMA (Seluruh logika Python)
│   ├── __init__.py             # Berkas kosong penanda paket internal Python
│   ├── config.py               # Pusat manajemen jalur (path) dan variabel global
│   ├── model_worker.py         # Thread latar belakang pengolah MediaPipe & TensorFlow[cite: 1, 2]
│   ├── ui.py                   # Struktur tata letak grafis antarmuka PyQt5[cite: 1, 2]
│   └── utils.py                # Fungsi pembantu untuk visualisasi landmark objek[cite: 1, 2]
│
├── .gitignore                  # Berkas konfigurasi pengabaian file sampah Git[cite: 1, 2]
├── main.py                     # ENTRY POINT UTAMA untuk mengeksekusi aplikasi[cite: 1, 2]
├── README.md                   # Dokumentasi utama repositori GitHub[cite: 1, 2]
├── requirements.txt            # Dependensi utama end-user (Core + TensorFlow)[cite: 1, 2]
├── requirements_base.txt       # Fondasi pustaka dasar aplikasi[cite: 1, 2]
└── requirements_dev.txt        # Dependensi khusus pengembang (Riset & Evaluasi)[cite: 1, 2]
```

## 🛠️ Panduan Instalasi & Cara Menjalankan

Ikuti rangkaian perintah di bawah ini pada Terminal atau PowerShell Anda untuk menyiapkan lingkungan sistem dan menjalankan aplikasi penerjemah bahasa isyarat.

### 1. Kloning Repositori dan Masuk ke Direktori

```bash
# Kloning repositori dari GitHub
git clone https://github.com/Geranaa/bisindo-sign-language-rnn-cnn-hybrid.git

# Masuk ke dalam direktori utama proyek
cd bisindo-sign-language-rnn-cnn-hybrid
```

### 2. Menyiapkan Environment Virtual

```bash
# Menyiapkan virtual environment dengan nama "venv"
python -m venv venv

# Aktifkan virtual environment di Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

### 3. Instalasi Paket-paket yang Dibutuhkan

```bash
# Upgrade pip ke versi terbaru
pip install --upgrade pip

# Instalasi dependensi yang dibutuhkan
pip install -r requirements.txt

# Instalasi dependensi yang dibutuhkan (Khusus pengembang)
pip install -r requirements_dev.txt
```

### 4. Menjalankan Aplikasi

```bash
# Menjalankan aplikasi
python main.py
```

## 🚀 Panduan Operasional: Cara Menjalankan & Demonstrasi Aplikasi

Ikuti langkah-langkah di bawah ini untuk memastikan aplikasi berjalan tanpa hambatan saat sesi demonstrasi atau pengujian sistem:

### 1. Tahap Persiapan Perangkat Keras (Hardware)

- Pastikan lampu ruangan cukup terang agar kamera (_webcam_) dapat menangkap titik koordinat tubuh dengan jelas.
- Posisikan kamera sejajar dengan dada atau wajah Anda.
- Pastikan latar belakang Anda tidak terlalu ramai atau memiliki objek bergerak lain agar tidak mengganggu deteksi _MediaPipe Holistic_.

### 2. Skenario Pengujian Real-Time di Antarmuka (GUI)

- Pastikan tanda virtual environment (venv) sudah aktif pada terminal Anda sebelum mengeksekusi perintah run aplikasi.
- Lakukan gerakan isyarat Bisindo secara kontinu di depan kamera setelah GUI PyQt5 tampil di layar monitor Anda.

## 📝 Lisensi

Repositori ini berlisensi [MIT](https://github.com/Geranaa/bisindo-sign-language-rnn-cnn-hybrid/blob/main/LICENSE).

## 📚 Daftar Pustaka (References)

### 🌐 Fondasi Komunikasi, Linguistik BISINDO, & Dampak Sosial

- **[1]** LSPR News, “Komunikasi Adalah: Definisi, Jenis, & Penggunaannya,” 2023 [Online] Available: [LSPR News](https://www.lspr.ac.id/definisi-jenis-penggunaannya-komunikasi/)
- **[2]** T. Bintoro, “Kemampuan Komunikasi Anak Tunarungu,” _Perspektif Ilmu Pendidikan_, vol 22, no XIII, p 13, 2010
- **[3]** K. D. Witari and H. T. A. Pratomo, “Hubungan Level Gangguan Pendengaran pada Kemampuan Artikulasi Anak Usia Sekolah di Surakarta,” _Jurnal Terapi Wicara dan Bahasa_, vol 1, no 1, pp 68–78, 2022
- **[4]** W. Kustiawan et al , “Pengantar Komunikasi Non Verbal,” _Jurnal Analisis Islami_, vol 11, no 1, p 143, 2022
- **[5]** N. Haliza, E. Kuntarto, and A. Kusmana, “Pemerolehan bahasa anak berkebutuhan khusus (tunarungu) dalam memahami bahasa,” _Jurnal Genre (Bahasa, Sastra, dan Pembelajarannya)_, vol 2, no 1, pp 5–11, 2020
- **[6]** A. S. Nugraheni, A. P. Husain, and H. Unayah, “Optimalisasi Penggunaan Bahasa Isyarat Dengan Sibi Dan Bisindo Pada Mahasiswa Difabel Tunarungu Di Prodi Pgmi Uin Sunan Kalijaga,” _Jurnal Holistika_, vol 5, no 1, p 28, 2023
- **[7]** Pemerintah Pusat Republik Indonesia, “Peraturan Pemerintah (PP) Nomor 60 Tahun 2020 tentang Unit Layanan Disabilitas Bidang Ketenagakerjaan,” _Kemenkumham_, no 031409, 2020
- **[8]** R. Avifah et al , “Komunikasi terapeutik nakes pada pasien tunarungu,” vol 13, no 1, pp 540–546, 2025

### 🤖 Teori & Alur Kerja Kecerdasan Buatan (AI/ML)

- **[9]** M. Masooma, “ANN vs CNN vs RNN: Neural Networks Guide,” 2024 [Online] Available: [Levity AI Blog](https://levity.ai/blog/neural-networks-cnn-ann-rnn) _[Accessed: 09-Apr-2025]_
- **[10]** P. David, “CNN vs. RNN: How are they different?,” 2024 [Online] Available: [TechTarget Enterprise AI](https://www.techtarget.com/searchenterpriseai/feature/CNN-vs-RNN-How-they-differ-and-where-they-overlap) _[Accessed: 09-Apr-2025]_
- **[11]** E. Jiménez-Arberas and E. Díez, “Psychosocial impact of assistive devices and other technologies on deaf and hard of hearing people,” _International Journal of Environmental Research and Public Health_, vol 18, no 14, 2021
- **[12]** A. M. Angel, “Machine Learning Workflow: Langkah-Langkah Praktis untuk Membangun Model AI,” 2024 [Online] Available: [Dicoding Blog](https://www.dicoding.com/blog/machine-learning-workflow-langkah-langkah-praktis-untuk-membangun-model-ai/) _[Accessed: 15-Apr-2025]_

### 💻 Penelitian Terdahulu & Komparasi Sistem Bahasa Isyarat

- **[13]** Nasha Hikmatia A.E. and M. I. Zul, “Aplikasi Penerjemah Bahasa Isyarat Indonesia menjadi Suara berbasis Android menggunakan Tensorflow,” _Jurnal Komputer Terapan_, vol 7, no 1, pp 74–83, 2021
- **[14]** R. H. Alfikri, M. S. Utomo, H. Februariyanti, and E. Nurwahyudi, “Pembangunan Aplikasi Penerjemah Bahasa Isyarat Dengan Metode Cnn Berbasis Android,” _Jurnal Teknoinfo_, vol 16, no 2, p 183, 2022
- **[15]** A. Vivi, F. Silalahi, A. S. Budi, and J. S. Ega, “BISINDO MENGGUNAKAN METODE YOLOv5 BERBASIS MOBILE,” vol 11, no 3, pp 13–25, 2024
- **[16]** S. Nur, A. N. Assyifa, and H. Nurjannah, “Pengembangan Aplikasi Penerjemah Bahasa Isyarat Indonesia (Bisindo) Menggunakan Metode Long-Short Term Memory,” _EDUSAINTEK Jurnal Pendidikan, Sains dan Teknologi_, vol 11, no 1, pp 13–30, 2023
- **[17]** “Mengenal Bahasa Isyarat di Indonesia: SIBI dan BISINDO,” 2024 [Online] Available: [DitSMP Kemendikbud](https://ditsmp.dikdasmen.go.id/ragam-informasi/article/mengenal-bahasa-isyarat-di-indonesia-sibi-dan-bisindo) _[Accessed: 16-Apr-2025]_
