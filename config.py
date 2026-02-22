"""
Konfigurasi global untuk Cliping Video V1.

Semua settings yang digunakan di seluruh pipeline didefinisikan di sini.
Bisa di-override via CLI arguments di main.py.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()  # Load environment variables dari file .env

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "clips"
TEMP_DIR = BASE_DIR / "temp"
STYLES_DIR = BASE_DIR / "styles"
THUMBNAILS_DIR = OUTPUT_DIR / "thumbnails"

# ─── YouTube Download ────────────────────────────────────────────────────────
YOUTUBE_URL: str = ""  # Diisi via CLI atau langsung di sini

# ─── Whisper Transcription ────────────────────────────────────────────────────
WHISPER_MODEL: str = "base"  # tiny / base / small / medium / large
WHISPER_LANGUAGE: str | None = None  # None = auto-detect, "id" = Indonesian, "en" = English

# ─── AI Selector ──────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")
AI_MODEL: str = os.environ.get("AI_MODEL", "gemini-2.5-flash")  # Model LLM untuk scoring
MIN_SCORE: int = 50  # Skor minimum untuk clip diproses (0-100)
MAX_CLIPS: int = 5  # Maksimum jumlah clip per video

# ─── Video Processing ────────────────────────────────────────────────────────
MIN_CLIP_DURATION: int = 15  # Durasi minimum clip (detik)
MAX_CLIP_DURATION: int = 60  # Durasi maksimum clip (detik)
TARGET_RESOLUTION: tuple[int, int] = (1080, 1920)  # (width, height) — 9:16 vertical
TARGET_FPS: int = 30  # FPS output

# ─── Face Tracking ────────────────────────────────────────────────────────────
FACE_DETECTION_CONFIDENCE: float = 0.5  # Minimum confidence untuk face detection
SMOOTHING_WINDOW: int = 15  # Jumlah frame untuk smoothing crop position

# ─── Caption Style ────────────────────────────────────────────────────────────
CAPTION_STYLE: str = "Modern Bold"  # Style caption dari styles/ folder
CAPTION_POSITION: str = "bottom"  # top / center / bottom
CAPTION_MAX_WORDS: int = 3  # Maksimum kata yang ditampilkan sekaligus


def ensure_directories() -> None:
    """Pastikan semua directory yang diperlukan ada."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    STYLES_DIR.mkdir(parents=True, exist_ok=True)
    THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
