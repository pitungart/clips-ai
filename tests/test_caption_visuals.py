"""
Test Caption Visuals.

Memastikan caption dirender dengan benar (posisi, font, warna).
Test ini menggenerate frame sample dengan caption dan menyimpan ke output/.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

# Tambahkan project root ke path
sys.path.insert(0, str(Path(__file__).parent.parent))

from services.caption_maker import CaptionMaker, CaptionStyle, DEFAULT_STYLE


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


@pytest.fixture
def sample_frame() -> np.ndarray:
    """Buat frame sample 1080x1920 (9:16) dengan gradient background."""
    frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
    # Gradient biru-ungu
    for y in range(1920):
        ratio = y / 1920
        b = int(200 * (1 - ratio))
        g = int(50 * ratio)
        r = int(150 * ratio)
        frame[y, :] = (b, g, r)
    return frame


@pytest.fixture
def sample_words() -> list[dict]:
    """Sample word-level timestamps."""
    return [
        {"word": "Ini", "start": 0.0, "end": 0.3},
        {"word": "adalah", "start": 0.3, "end": 0.6},
        {"word": "contoh", "start": 0.6, "end": 1.0},
        {"word": "caption", "start": 1.0, "end": 1.4},
        {"word": "yang", "start": 1.4, "end": 1.6},
        {"word": "sangat", "start": 1.6, "end": 2.0},
        {"word": "keren", "start": 2.0, "end": 2.5},
        {"word": "sekali!", "start": 2.5, "end": 3.0},
    ]


@pytest.fixture
def caption_maker() -> CaptionMaker:
    """Create default CaptionMaker."""
    style = CaptionStyle(DEFAULT_STYLE)
    return CaptionMaker(style=style, max_words=3)


class TestCaptionRendering:
    """Test caption rendering pada frame."""

    def test_render_caption_produces_output(
        self, caption_maker: CaptionMaker, sample_frame: np.ndarray, sample_words: list[dict],
    ) -> None:
        """Caption harus mengubah frame (ada teks yang dirender)."""
        original = sample_frame.copy()

        result = caption_maker._render_caption_on_frame(
            sample_frame, sample_words, current_time=0.5,
            frame_width=1080, frame_height=1920,
        )

        # Frame harus berubah (ada caption yang dirender)
        assert not np.array_equal(original, result), "Caption should modify the frame"

        # Simpan output untuk visual inspection
        output_path = OUTPUT_DIR / "test_caption_basic.png"
        cv2.imwrite(str(output_path), result)

    def test_no_caption_outside_range(
        self, caption_maker: CaptionMaker, sample_frame: np.ndarray, sample_words: list[dict],
    ) -> None:
        """Tidak ada caption jika current_time di luar range semua words."""
        original = sample_frame.copy()

        result = caption_maker._render_caption_on_frame(
            sample_frame, sample_words, current_time=99.0,
            frame_width=1080, frame_height=1920,
        )

        # Frame seharusnya tidak berubah
        assert np.array_equal(original, result), "No caption should be rendered outside word range"

    def test_highlight_active_word(
        self, caption_maker: CaptionMaker, sample_frame: np.ndarray, sample_words: list[dict],
    ) -> None:
        """Kata aktif harus di-highlight dengan warna berbeda."""
        # Render di waktu yang berbeda
        result_t1 = caption_maker._render_caption_on_frame(
            sample_frame.copy(), sample_words, current_time=0.1,
            frame_width=1080, frame_height=1920,
        )
        result_t2 = caption_maker._render_caption_on_frame(
            sample_frame.copy(), sample_words, current_time=0.8,
            frame_width=1080, frame_height=1920,
        )

        # Kedua frame harus berbeda karena highlight kata yang berbeda
        assert not np.array_equal(result_t1, result_t2), "Different active words should produce different frames"

        # Simpan untuk visual comparison
        cv2.imwrite(str(OUTPUT_DIR / "test_highlight_word1.png"), result_t1)
        cv2.imwrite(str(OUTPUT_DIR / "test_highlight_word2.png"), result_t2)

    def test_caption_position_bottom(
        self, sample_frame: np.ndarray, sample_words: list[dict],
    ) -> None:
        """Caption posisi bottom harus ada di bagian bawah frame."""
        style_dict = DEFAULT_STYLE.copy()
        style_dict["position"] = "bottom"
        style = CaptionStyle(style_dict)
        maker = CaptionMaker(style=style, max_words=3)

        result = maker._render_caption_on_frame(
            sample_frame.copy(), sample_words, current_time=0.5,
            frame_width=1080, frame_height=1920,
        )

        # Cek bahwa bagian bawah frame berubah
        bottom_region = result[1700:, :, :]
        original_bottom = sample_frame[1700:, :, :]
        assert not np.array_equal(bottom_region, original_bottom), "Bottom region should have caption"

        cv2.imwrite(str(OUTPUT_DIR / "test_position_bottom.png"), result)

    def test_caption_position_top(
        self, sample_frame: np.ndarray, sample_words: list[dict],
    ) -> None:
        """Caption posisi top harus ada di bagian atas frame."""
        style_dict = DEFAULT_STYLE.copy()
        style_dict["position"] = "top"
        style_dict["margin_top"] = 50
        style = CaptionStyle(style_dict)
        maker = CaptionMaker(style=style, max_words=3)

        result = maker._render_caption_on_frame(
            sample_frame.copy(), sample_words, current_time=0.5,
            frame_width=1080, frame_height=1920,
        )

        # Cek bahwa bagian atas frame berubah
        top_region = result[:200, :, :]
        original_top = sample_frame[:200, :, :]
        assert not np.array_equal(top_region, original_top), "Top region should have caption"

        cv2.imwrite(str(OUTPUT_DIR / "test_position_top.png"), result)


class TestCaptionStyle:
    """Test CaptionStyle loading."""

    def test_default_style(self) -> None:
        """Default style harus punya semua fields."""
        style = CaptionStyle.default()
        assert style.name == "Clean White"
        assert style.font_size == 64
        assert style.text_color == (255, 255, 255)
        assert style.position == "bottom"

    def test_custom_style(self) -> None:
        """Custom style harus override default values."""
        custom = {
            "name": "Bold Red",
            "font_size": 80,
            "text_color": [255, 0, 0],
        }
        style = CaptionStyle(custom)
        assert style.name == "Bold Red"
        assert style.font_size == 80
        assert style.text_color == [255, 0, 0]
        # Default values tetap ada
        assert style.outline_width == 3
        assert style.position == "bottom"

    def test_load_from_file(self, tmp_path: Path) -> None:
        """Style harus bisa diload dari JSON file."""
        import json

        style_data = {
            "name": "Test Style",
            "font_size": 48,
            "text_color": [255, 255, 0],
        }

        style_file = tmp_path / "test_style.json"
        with open(style_file, "w") as f:
            json.dump(style_data, f)

        style = CaptionStyle.from_file(style_file)
        assert style.name == "Test Style"
        assert style.font_size == 48


class TestWordSelection:
    """Test pemilihan kata aktif."""

    def test_get_active_words_basic(
        self, caption_maker: CaptionMaker, sample_words: list[dict],
    ) -> None:
        """Harus return kata-kata yang sesuai dengan current_time."""
        words = caption_maker._get_active_words(sample_words, 0.5)
        assert len(words) > 0
        # Harus mengandung kata yang aktif di waktu 0.5s
        word_texts = [w["word"] for w in words]
        assert any(w in word_texts for w in ["Ini", "adalah", "contoh"])

    def test_get_active_words_respects_max(
        self, caption_maker: CaptionMaker, sample_words: list[dict],
    ) -> None:
        """Jumlah kata aktif tidak boleh melebihi max_words."""
        words = caption_maker._get_active_words(sample_words, 0.5)
        assert len(words) <= caption_maker.max_words

    def test_get_active_words_empty_for_invalid_time(
        self, caption_maker: CaptionMaker, sample_words: list[dict],
    ) -> None:
        """Harus return empty list jika tidak ada kata di waktu tersebut."""
        words = caption_maker._get_active_words(sample_words, 99.0)
        assert len(words) == 0
