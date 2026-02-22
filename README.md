# 🎬 Cliping Video V1

**Cliping Video V1** adalah *tool* otomatis (berbasis Python) untuk memotong video panjang (terutama dari YouTube) menjadi *short-form viral clips* (berformat 9:16 vertical) yang siap diunggah ke TikTok, Instagram Reels, dan YouTube Shorts. 

Tool ini menggunakan teknologi AI untuk memilih momen-momen terbaik, melakukan *face tracking* untuk auto-crop agar wajah pembicara selalu berada di tengah layar, dan secara otomatis menambahkan *caption* dinamis bergaya modern.

---

## ✨ Fitur Utama

- **📥 YouTube Downloader**: Secara otomatis mengunduh video original dengan kualitas terbaik langsung dari YouTube.
- **🎙️ Transkripsi AI (Whisper)**: Mengubah audio menjadi teks lengkap beserta *timestamps* per kata menggunakan OpenAI Whisper. (Berjalan secara lokal)
- **🤖 Smart AI Scoring**: Menggunakan LLM (Gemini) untuk menganalisis transkrip dan memilih momen/segmen video yang paling berpotensi viral (berdasarkan hook, emosi, dan kejelasan).
- **👤 Dynamic Face Tracking**: Mendeteksi dan melacak pergerakan wajah pembicara utama untuk melakukan auto-crop ke format vertikal (9:16) secara halus dan tidak *jittery*.
- **📝 Modern Dynamic Captions**: Membuat dan menempelkan teks subtitle per kata layaknya video dari konten kreator ternama, lengkap dengan dukungan *custom styling*.

---

## 🛠️ Prasyarat (Prerequisites)

Sebelum menjalankan tool ini, pastikan sistem Anda sudah memiliki:

1. **Python 3.11+**
2. **[uv](https://github.com/astral-sh/uv)** - Dependency & project manager yang super cepat.
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   # atau jika menggunakan Homebrew di Mac:
   # brew install uv
   ```
3. **FFmpeg** - Digunakan secara ekstensif untuk memproses video & audio.
   - **Mac**: `brew install ffmpeg`
   - **Windows**: [Download melalui situs resmi FFmpeg](https://ffmpeg.org/download.html) atau gunakan `winget install ffmpeg`
   - **Linux**: `sudo apt install ffmpeg`
4. **Gemini API Key** - Diperlukan untuk proses pemilihan momen viral oleh AI.

---

## 🚀 Panduan Instalasi

1. **Clone repository ini:**
   ```bash
   git clone https://github.com/yourusername/clips-ai.git
   cd clips-ai
   ```

2. **Sinkronisasi Dependencies:**
   Gunakan `uv` untuk secara otomatis menginstal semua paket dan membuat virtual environment:
   ```bash
   uv sync
   ```

3. **Atur Konfigurasi di File `.env`:**
   Salin file `.env.example` menjadi `.env`:
   ```bash
   cp .env.example .env
   ```
   Lalu buka file `.env` tersebut dan isikan kredensial Anda:
   ```env
   # Masukkan API Key GEMINI Anda di sini
   GEMINI_API_KEY="AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"

   # Model LLM Gemini yang akan digunakan
   AI_MODEL="gemini-2.5-flash"
   ```

---

## ⚙️ Konfigurasi (`config.py`)

File `config.py` menyimpan pengaturan global sistem. Anda dapat memodifikasi nilai di dalamnya untuk mengubah perilaku sistem:

| Variabel | Fungsi | Default |
| -------- | ------ | ------- |
| `YOUTUBE_URL` | URL video default yang diproses jika tidak ada input argumen | (Kosong) |
| `MIN_CLIP_DURATION` | Durasi minimal *clip* dalam detik | `15` |
| `MAX_CLIP_DURATION` | Durasi maksimal *clip* dalam detik | `60` |
| `MIN_SCORE` | Batas nilai minimal potensial dari AI untuk di *render* | `50` |
| `WHISPER_MODEL` | Ukuran model transkripsi (`tiny`, `base`, `small`, dll) | `"base"` |
| `TARGET_RESOLUTION`| Resolusi output video (Width x Height) | `(1080, 1920)` |

---

## 💻 Cara Penggunaan

Terdapat beberapa cara untuk menjalankan script, mulai dari paling dasar menggunakan default *config* hingga menyertakan parameter sendiri.

**Standard Run:**
```bash
uv run main.py --url "https://youtube.com/watch?v=abcxyz"
```

**Dengan Custom Caption Style & Whisper Model:**
```bash
uv run main.py --url "https://youtube.com/watch?v=abcxyz" --style "Clean White" --whisper-model "small"
```

**Membatasi Jumlah Klip dan Skor Minimal:**
```bash
uv run main.py --url "https://youtube.com/watch?v=abcxyz" --max-clips 3 --min-score 70
```

### 📁 Output / Hasil

Hasil render video akhir beserta *caption* akan secara otomatis tersimpan di folder `clips/` dengan format penamaan:
`clip_{urutan}_{skor}pts_{id_video}.mp4`

Contoh: `clip_1_90pts_MNdwpqoogJA.mp4`

---

## 🧪 Testing

Project ini menggunakan `pytest` untuk memastikan stabilitas kode:
```bash
# Menjalankan seluruh test
uv run pytest
```
*Pastikan Anda terhubung dengan koneksi internet untuk beberapa proses test instalasi.*

---

## ❓ Troubleshooting

- **`FFmpeg not found`** 👉 Pastikan program FFmpeg sudah terinstal dan ditambahkan pada system PATH.
- **Process memakan banyak RAM (Out of Memory - Whisper)** 👉 Turunkan model ke `tiny` via argumen `--whisper-model tiny`.
- **Tidak dapat menemukan Gemini Key** 👉 Pastikan Anda sudah menyalin `.env.example` ke `.env` dan mengisi `GEMINI_API_KEY` di dalamnya.

---

## 📌 Alur Kerja Sistem (Pipeline)

1. `youtube_downloader.py`: Download video resolusi tinggi.
2. `whisper_transcriber.py`: Ekstrak audio -> Teks + Timestamps.
3. `ai_selector.py`: LLM menganalisa emosi, intonasi, & *hook*.
4. `face_tracker.py`: Mengeksplorasi koordinat wajah speaker secara *smooth*.
5. `video_processor.py`: Pemotongan *region* vertikal (1080x1920).
6. `caption_maker.py`: Visualisasi kata per kata sesuai dengan frame *timestamp*.

*Dibuat untuk kebutuhan Automation & Faceless Creator! 🚀.*