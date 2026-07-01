## ⚙️ Cara Clone & Instalasi via Terminal

Untuk mengunduh dan menjalankan proyek ini langsung dari terminal, ikuti langkah-langkah berikut:

1. Buka terminal (Command Prompt, PowerShell, atau Git Bash).
2. Unduh (*clone*) repositori ini ke komputer Anda dengan menjalankan perintah:
   ```bash
   git clone https://github.com/KevinSaputra04/laziness-detector.git
   ```
3. Masuk ke dalam folder proyek yang baru saja diunduh:
   ```bash
   cd laziness-detector
   ```
4. Buat dan aktifkan lingkungan virtual (*Virtual Environment*):
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
5. Instal semua pustaka yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
   *(Catatan: Pastikan Anda telah menginstal PyTorch versi CUDA jika menggunakan kartu grafis NVIDIA untuk mendapatkan performa maksimal).*

6. Buat folder bernama `sfx` di dalam direktori utama proyek, lalu masukkan minimal 1 file audio (`.wav` atau `.mp3`) yang akan digunakan sebagai suara sirine alarm.

7. Jalankan aplikasi:
   ```bash
   python app.py
   ```
8. Akses halaman Command Center melalui web *browser* di `http://localhost:5000`.

*note: Project ini dikembangkan menggunakan python 3.12.9