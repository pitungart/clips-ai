"""
Test Dynamic Tracking.

Memastikan face tracking mengikuti gerakan wajah secara akurat.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from services.face_tracker import FaceTracker, CropRegion


OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def create_test_video_with_face(
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    duration: float = 3.0,
    face_movement: str = "static",
) -> Path:
    """
    Buat video test sederhana dengan 'wajah' simulasi (lingkaran).

    Args:
        output_path: Path output video.
        width: Lebar video.
        height: Tinggi video.
        fps: Frame rate.
        duration: Durasi video (detik).
        face_movement: Jenis gerakan ('static', 'horizontal', 'diagonal').

    Returns:
        Path ke video yang dibuat.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    total_frames = int(fps * duration)

    for i in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)  # Dark grey background

        # Hitung posisi "wajah"
        progress = i / total_frames

        if face_movement == "static":
            cx, cy = width // 2, height // 2
        elif face_movement == "horizontal":
            cx = int(width * 0.3 + (width * 0.4) * progress)
            cy = height // 2
        elif face_movement == "diagonal":
            cx = int(width * 0.2 + (width * 0.6) * progress)
            cy = int(height * 0.3 + (height * 0.4) * progress)
        else:
            cx, cy = width // 2, height // 2

        # Gambar "wajah" (lingkaran skin-color)
        face_radius = 80
        cv2.circle(frame, (cx, cy), face_radius, (140, 180, 220), -1)  # Skin-like
        # Mata
        cv2.circle(frame, (cx - 25, cy - 15), 8, (50, 50, 50), -1)
        cv2.circle(frame, (cx + 25, cy - 15), 8, (50, 50, 50), -1)
        # Mulut
        cv2.ellipse(frame, (cx, cy + 25), (20, 10), 0, 0, 180, (50, 50, 50), 2)

        out.write(frame)

    out.release()
    return output_path


class TestCropRegion:
    """Test CropRegion data class."""

    def test_center_calculation(self) -> None:
        """CropRegion center harus benar."""
        region = CropRegion(x=100, y=200, width=400, height=600)
        assert region.center_x == 300
        assert region.center_y == 500

    def test_to_tuple(self) -> None:
        """to_tuple harus return (x, y, w, h)."""
        region = CropRegion(x=10, y=20, width=30, height=40)
        assert region.to_tuple() == (10, 20, 30, 40)


class TestFaceTrackerLogic:
    """Test logic internal FaceTracker (tanpa perlu video real)."""

    @pytest.fixture
    def tracker(self) -> FaceTracker:
        return FaceTracker(smoothing_window=5)

    def test_calculate_crop_size_landscape(self, tracker: FaceTracker) -> None:
        """Crop size untuk video landscape (1920x1080) harus 9:16."""
        cw, ch = tracker._calculate_crop_size(1920, 1080)
        # Crop height = frame height = 1080
        # Crop width = 1080 * 9/16 = 607.5 → 607
        assert ch == 1080
        assert cw == int(1080 * 9 / 16)
        # Verify aspect ratio
        ratio = cw / ch
        assert abs(ratio - 9 / 16) < 0.01

    def test_calculate_crop_size_portrait(self, tracker: FaceTracker) -> None:
        """Crop size untuk video portrait harus tetap 9:16."""
        cw, ch = tracker._calculate_crop_size(1080, 1920)
        ratio = cw / ch
        assert abs(ratio - 9 / 16) < 0.01

    def test_fill_gaps_all_detected(self, tracker: FaceTracker) -> None:
        """Jika semua frame terdeteksi, tidak ada gap filling."""
        positions = [(100, 200), (110, 210), (120, 220)]
        filled = tracker._fill_gaps(positions, 1920, 1080)
        assert filled == positions

    def test_fill_gaps_some_missing(self, tracker: FaceTracker) -> None:
        """Gap di tengah harus di-fill dengan forward fill."""
        positions = [(100, 200), None, None, (130, 230)]
        filled = tracker._fill_gaps(positions, 1920, 1080)
        assert len(filled) == 4
        assert all(p is not None for p in filled)
        # Gap harus di-fill forward dari (100, 200)
        assert filled[1] == (100, 200)
        assert filled[2] == (100, 200)

    def test_fill_gaps_all_missing(self, tracker: FaceTracker) -> None:
        """Jika semua frame None, gunakan center."""
        positions = [None, None, None]
        filled = tracker._fill_gaps(positions, 1920, 1080)
        center = (960, 540)
        assert all(p == center for p in filled)

    def test_smooth_positions_reduces_jitter(self, tracker: FaceTracker) -> None:
        """Smoothing harus mengurangi variasi posisi."""
        # Posisi yang "jittery"
        np.random.seed(42)
        base_positions = [(500 + int(np.random.randn() * 50), 400) for _ in range(30)]

        smoothed = tracker._smooth_positions(base_positions)

        # Hitung variance
        original_var = np.var([p[0] for p in base_positions])
        smoothed_var = np.var([p[0] for p in smoothed])

        # Smoothed harus punya variance lebih rendah
        assert smoothed_var < original_var, "Smoothing should reduce position variance"

    def test_positions_to_crop_regions_clamped(self, tracker: FaceTracker) -> None:
        """Crop regions harus di-clamp ke frame boundaries."""
        positions = [(0, 0), (1920, 1080)]  # Beyond boundaries
        regions = tracker._positions_to_crop_regions(
            positions, crop_width=600, crop_height=1080,
            frame_width=1920, frame_height=1080,
        )

        for region in regions:
            assert region.x >= 0
            assert region.y >= 0
            assert region.x + region.width <= 1920
            assert region.y + region.height <= 1080


class TestFaceTrackerIntegration:
    """Integration test dengan video simulasi."""

    @pytest.fixture
    def test_video(self, tmp_path: Path) -> Path:
        """Generate video test."""
        video_path = tmp_path / "test_face.mp4"
        return create_test_video_with_face(video_path, duration=1.0)

    def test_track_faces_returns_regions(
        self, test_video: Path,
    ) -> None:
        """track_faces harus return list CropRegion."""
        tracker = FaceTracker(detection_confidence=0.3, smoothing_window=3)
        regions = tracker.track_faces(test_video)

        assert len(regions) > 0
        assert all(isinstance(r, CropRegion) for r in regions)

    def test_crop_regions_correct_aspect_ratio(
        self, test_video: Path,
    ) -> None:
        """Semua crop regions harus punya aspect ratio 9:16."""
        tracker = FaceTracker(detection_confidence=0.3, smoothing_window=3)
        regions = tracker.track_faces(test_video)

        for region in regions:
            ratio = region.width / region.height
            assert abs(ratio - 9 / 16) < 0.02, (
                f"Aspect ratio {ratio:.3f} should be close to {9/16:.3f}"
            )
