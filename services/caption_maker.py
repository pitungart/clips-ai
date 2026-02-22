"""
Caption Maker Service.

Generate dan overlay caption/subtitle ke video menggunakan word-level timestamps.
Mendukung berbagai style (Clean White, Bold, dll).
Caption ditampilkan word-by-word seperti style TikTok/Reels populer.
"""

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


# ─── Default Caption Style ──────────────────────────────────────────────────
DEFAULT_STYLE = {
    "name": "Clean White",
    "font_family": "Arial",
    "font_size": 64,
    "font_bold": True,
    "text_color": (255, 255, 255),  # White
    "highlight_color": (0, 200, 255),  # Cyan/blue highlight untuk kata aktif
    "outline_color": (0, 0, 0),  # Black outline
    "outline_width": 3,
    "shadow_color": (0, 0, 0, 128),  # Semi-transparent black shadow
    "shadow_offset": (3, 3),
    "position": "bottom",  # top / center / bottom
    "margin_bottom": 150,  # Pixel dari bawah
    "margin_top": 100,  # Pixel dari atas
    "background": None,  # None = transparent, atau (r, g, b, a)
    "background_padding": 20,
    "max_words_display": 3,  # Maksimum kata yang ditampilkan sekaligus
    "line_spacing": 10,
}


class CaptionStyle:
    """Representasi style caption."""

    def __init__(self, style_dict: dict[str, Any]) -> None:
        for key, value in DEFAULT_STYLE.items():
            val = style_dict.get(key, value)
            if isinstance(val, list):
                val = tuple(val)
            setattr(self, key, val)

    @classmethod
    def from_file(cls, style_path: Path) -> "CaptionStyle":
        """Load style dari JSON file."""
        with open(style_path) as f:
            data = json.load(f)
        return cls(data)

    @classmethod
    def default(cls) -> "CaptionStyle":
        """Dapatkan default style."""
        return cls(DEFAULT_STYLE)


class CaptionMaker:
    """Generate dan overlay caption ke video."""

    def __init__(
        self,
        style: CaptionStyle | None = None,
        styles_dir: Path | None = None,
        max_words: int = 3,
    ) -> None:
        """
        Inisialisasi caption maker.

        Args:
            style: CaptionStyle object. Jika None, gunakan default.
            styles_dir: Directory berisi style files.
            max_words: Jumlah kata maksimum yang ditampilkan bersamaan.
        """
        self.style = style or CaptionStyle.default()
        self.styles_dir = styles_dir
        self.max_words = max_words
        self._font: ImageFont.FreeTypeFont | None = None

    def _get_font(self) -> ImageFont.FreeTypeFont:
        """Load font, dengan fallback ke default."""
        if self._font is not None:
            return self._font

        font_size = self.style.font_size

        # Coba load font by name
        try:
            self._font = ImageFont.truetype(self.style.font_family, font_size)
            return self._font
        except (OSError, IOError):
            pass

        # Coba beberapa common font paths
        common_fonts = [
            "/System/Library/Fonts/SFNSMono.ttf",  # macOS
            "/System/Library/Fonts/Helvetica.ttc",  # macOS
            "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Linux
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",  # Linux
            "C:/Windows/Fonts/arial.ttf",  # Windows
            "C:/Windows/Fonts/arialbd.ttf",  # Windows Bold
        ]

        for font_path in common_fonts:
            try:
                self._font = ImageFont.truetype(font_path, font_size)
                logger.info(f"  📝 Using font: {font_path}")
                return self._font
            except (OSError, IOError):
                continue

        # Ultimate fallback: default font
        logger.warning("⚠️ No TrueType font found, using default")
        self._font = ImageFont.load_default()
        return self._font

    def add_captions(
        self,
        video_path: Path,
        words: list[dict],
        output_path: Path,
        clip_start_time: float = 0.0,
    ) -> Path:
        """
        Tambahkan caption ke video.

        Args:
            video_path: Path ke video yang sudah di-crop.
            words: List word dicts dengan keys: word, start, end.
            output_path: Path output file.
            clip_start_time: Waktu mulai clip di video original (untuk offset).

        Returns:
            Path ke video dengan caption.
        """
        logger.info(f"📝 Adding captions to: {video_path.name}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Prepare output (temp file, nanti merge audio)
        temp_path = Path(tempfile.mktemp(suffix=".mp4"))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            str(temp_path), fourcc, fps, (frame_width, frame_height)
        )

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_time = clip_start_time + (frame_idx / fps)

            # Render caption pada frame
            frame_with_caption = self._render_caption_on_frame(
                frame, words, current_time, frame_width, frame_height
            )

            out.write(frame_with_caption)
            frame_idx += 1

            if frame_idx % 100 == 0:
                logger.info(f"  📝 Captioned {frame_idx}/{total_frames} frames...")

        cap.release()
        out.release()

        # Merge audio dari source video
        self._merge_with_audio(video_path, temp_path, output_path)

        # Cleanup temp
        if temp_path.exists():
            temp_path.unlink()

        logger.info(f"✅ Captions added: {output_path}")
        return output_path

    def _render_caption_on_frame(
        self,
        frame: np.ndarray,
        words: list[dict],
        current_time: float,
        frame_width: int,
        frame_height: int,
    ) -> np.ndarray:
        """Render caption untuk satu frame."""
        # Cari kata-kata yang aktif saat ini
        active_words = self._get_active_words(words, current_time)

        if not active_words:
            return frame

        # Convert OpenCV frame (BGR) ke PIL Image (RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_image)
        font = self._get_font()

        # Render setiap kata
        self._draw_words(
            draw, active_words, current_time, font, frame_width, frame_height
        )

        # Convert balik ke OpenCV format
        result = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        return result

    def _get_active_words(
        self, words: list[dict], current_time: float,
    ) -> list[dict]:
        """Dapatkan kata-kata yang harus ditampilkan saat ini."""
        # Cari kata yang sedang aktif (current_time ada di antara start-end)
        current_word_idx = None
        for i, word in enumerate(words):
            if word["start"] <= current_time <= word["end"]:
                current_word_idx = i
                break

        if current_word_idx is None:
            # Cari kata terakhir yang sudah selesai tapi belum ada kata berikutnya
            for i, word in enumerate(words):
                if word["end"] <= current_time:
                    if i + 1 < len(words) and words[i + 1]["start"] > current_time:
                        current_word_idx = i
                        break

        if current_word_idx is None:
            return []

        # Ambil window kata (max_words kata di sekitar kata aktif)
        max_w = self.max_words
        # Grup kata berdasarkan chunk
        chunk_start = (current_word_idx // max_w) * max_w
        chunk_end = min(chunk_start + max_w, len(words))

        result = []
        for i in range(chunk_start, chunk_end):
            word_data = words[i].copy()
            word_data["is_active"] = (i == current_word_idx)
            result.append(word_data)

        return result

    def _draw_words(
        self,
        draw: ImageDraw.Draw,
        active_words: list[dict],
        current_time: float,
        font: ImageFont.FreeTypeFont,
        frame_width: int,
        frame_height: int,
    ) -> None:
        """Draw kata-kata pada frame dengan gaya estetis (Viral Style)."""
        # 1. Force Uppercase (Standard Viral)
        processed_words = []
        for w in active_words:
            w_copy = w.copy()
            w_copy["word"] = w["word"].upper()
            processed_words.append(w_copy)

        # 2. Hitung total width
        full_text = " ".join(w["word"] for w in processed_words)
        bbox = draw.textbbox((0, 0), full_text, font=font)
        text_width = bbox[2] - bbox[0]
        
        # Gunakan ascent/descent untuk centering vertikal yang stabil
        ascent, descent = font.getmetrics()
        text_height = ascent + descent

        # 3. Tentukan posisi vertikal (Y)
        if self.style.position == "top":
            y = self.style.margin_top
        elif self.style.position == "center":
            y = (frame_height - text_height) // 2
        else:  # bottom
            y = frame_height - text_height - self.style.margin_bottom

        x_offset = (frame_width - text_width) // 2

        # 4. Render setiap kata
        for word_data in processed_words:
            word = word_data["word"]
            is_active = word_data.get("is_active", False)
            
            w_bbox = draw.textbbox((0, 0), word, font=font)
            w_w = w_bbox[2] - w_bbox[0]
            
            # Draw Highlight Pill (Hanya untuk kata aktif)
            if is_active:
                pad_x = 25
                pad_y = 15
                # Center-aligned pill
                pill_y1 = y - pad_y
                pill_y2 = y + text_height + pad_y
                draw.rounded_rectangle(
                    [x_offset - pad_x, pill_y1, x_offset + w_w + pad_x, pill_y2],
                    radius=15,
                    fill=tuple(self.style.highlight_color)
                )
                txt_color = (0, 0, 0)
            else:
                txt_color = tuple(self.style.text_color)
                # Drop shadow tebal agar premium
                if self.style.shadow_color:
                    sx, sy = self.style.shadow_offset
                    draw.text((x_offset + sx, y + sy), word, font=font, fill=tuple(self.style.shadow_color[:3]))
                # Subtle Outline
                if self.style.outline_width > 0:
                    draw.text((x_offset, y), word, font=font, fill=tuple(self.style.text_color), 
                             stroke_width=self.style.outline_width, stroke_fill=tuple(self.style.outline_color))

            # Draw Main Text (dengan vertical offset fix)
            # Menggunakan y - descent/2 seringkali membuat text terlihat lebih centered secara optik
            draw.text((x_offset, y), word, font=font, fill=txt_color)

            # Spacing antar kata
            space_w = draw.textbbox((0, 0), " ", font=font)[2] - draw.textbbox((0, 0), " ", font=font)[0]
            x_offset += w_w + space_w

    def _merge_with_audio(
        self, source_video: Path, captioned_video: Path, output_path: Path,
    ) -> None:
        """Merge video dengan caption bersama audio dari source."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(captioned_video),
            "-i", str(source_video),
            "-map", "0:v:0",
            "-map", "1:a:0?",  # ? = optional (jika ada audio)
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            "-shortest",
            str(output_path),
        ]

        try:
            subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            logger.warning(f"⚠️ Audio merge failed, copying video only: {e.stderr}")
            # Fallback: just encode video
            cmd_fallback = [
                "ffmpeg", "-y",
                "-i", str(captioned_video),
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                str(output_path),
            ]
            subprocess.run(cmd_fallback, capture_output=True, text=True, check=True)


def load_style(style_name: str, styles_dir: Path) -> CaptionStyle:
    """
    Load caption style by name.

    Args:
        style_name: Nama style (e.g., "Clean White").
        styles_dir: Directory berisi style files.

    Returns:
        CaptionStyle object.
    """
    # Normalize nama file
    filename = style_name.lower().replace(" ", "_") + ".json"
    style_path = styles_dir / filename

    if style_path.exists():
        logger.info(f"  🎨 Loading style: {style_name} ({style_path})")
        return CaptionStyle.from_file(style_path)
    else:
        logger.warning(
            f"⚠️ Style '{style_name}' not found at {style_path}, using default"
        )
        return CaptionStyle.default()
