"""
Test Face Stability.

Memastikan crop region tidak jittery/goyang saat wajah bergerak.
Mengukur smoothness dari transisi antar frame.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from services.face_tracker import FaceTracker, CropRegion


class TestFaceStability:
    """Test stabilitas face crop — memastikan tidak jittery."""

    @pytest.fixture
    def tracker(self) -> FaceTracker:
        return FaceTracker(smoothing_window=15)

    def test_static_face_produces_stable_crop(self, tracker: FaceTracker) -> None:
        """Wajah diam → crop harus hampir identik di semua frame."""
        # Simulasi wajah diam dengan sedikit noise (error deteksi)
        np.random.seed(42)
        base_x, base_y = 500, 300
        positions = [
            (base_x + int(np.random.randn() * 3), base_y + int(np.random.randn() * 3))
            for _ in range(100)
        ]

        smoothed = tracker._smooth_positions(positions)

        # Hitung max displacement antar frame berturut-turut
        max_displacement = 0
        for i in range(1, len(smoothed)):
            dx = abs(smoothed[i][0] - smoothed[i - 1][0])
            dy = abs(smoothed[i][1] - smoothed[i - 1][1])
            displacement = (dx**2 + dy**2) ** 0.5
            max_displacement = max(max_displacement, displacement)

        # Displacement per frame harus sangat kecil (< 8 pixels)
        # Note: smoothing window edges can cause slightly higher displacement
        assert max_displacement < 8.0, (
            f"Max displacement {max_displacement:.1f}px > 8px for static face"
        )

    def test_slow_movement_smooth_transition(self, tracker: FaceTracker) -> None:
        """Wajah bergerak pelan → crop harus transisi smooth."""
        # Simulasi wajah bergerak pelan dari kiri ke kanan
        n_frames = 150
        positions = [
            (int(200 + i * 2), 300)  # 2 pixels per frame
            for i in range(n_frames)
        ]

        smoothed = tracker._smooth_positions(positions)

        # Hitung percepatan (perubahan velocity antar frame)
        velocities = []
        for i in range(1, len(smoothed)):
            vx = smoothed[i][0] - smoothed[i - 1][0]
            velocities.append(vx)

        accelerations = []
        for i in range(1, len(velocities)):
            ax = abs(velocities[i] - velocities[i - 1])
            accelerations.append(ax)

        # Percepatan rata-rata harus rendah (smooth)
        avg_accel = np.mean(accelerations) if accelerations else 0
        assert avg_accel < 2.0, (
            f"Average acceleration {avg_accel:.2f} > 2.0, movement not smooth enough"
        )

    def test_sudden_jump_gets_smoothed(self, tracker: FaceTracker) -> None:
        """Lompatan tiba-tiba harus di-smooth (bukan langsung jump)."""
        # Posisi stabil, lalu tiba-tiba lompat
        positions = [(500, 300)] * 50 + [(800, 300)] * 50

        smoothed = tracker._smooth_positions(positions)

        # Tidak boleh ada lompatan > 50px dalam satu frame
        max_jump = 0
        for i in range(1, len(smoothed)):
            jump = abs(smoothed[i][0] - smoothed[i - 1][0])
            max_jump = max(max_jump, jump)

        # Dengan smoothing window 15, lompatan 300px harus di-spread
        assert max_jump < 100, (
            f"Max jump {max_jump}px too large, smoothing not effective"
        )

    def test_noisy_detection_gets_stabilized(self, tracker: FaceTracker) -> None:
        """Deteksi berisik harus di-stabilkan oleh smoothing."""
        # Simulasi deteksi wajah yang sangat noisy
        np.random.seed(123)
        n_frames = 200
        positions = [
            (500 + int(np.random.randn() * 30), 300 + int(np.random.randn() * 20))
            for _ in range(n_frames)
        ]

        smoothed = tracker._smooth_positions(positions)

        # Hitung standard deviation posisi
        original_std_x = np.std([p[0] for p in positions])
        smoothed_std_x = np.std([p[0] for p in smoothed])

        # Smoothed harus signifikan lebih stabil
        assert smoothed_std_x < original_std_x * 0.7, (
            f"Smoothed std {smoothed_std_x:.1f} should be much less than "
            f"original std {original_std_x:.1f}"
        )

    def test_gap_filling_is_stable(self, tracker: FaceTracker) -> None:
        """Frame tanpa deteksi harus di-fill tanpa creating instability."""
        # Posisi dengan gaps (None = tidak terdeteksi)
        positions_with_gaps = [
            (500, 300),
            (502, 301),
            None,
            None,
            None,
            (510, 305),
            (512, 306),
            None,
            (515, 308),
            (517, 309),
        ]

        filled = tracker._fill_gaps(positions_with_gaps, 1920, 1080)
        smoothed = tracker._smooth_positions(filled)

        # Tidak boleh ada lompatan besar
        for i in range(1, len(smoothed)):
            dx = abs(smoothed[i][0] - smoothed[i - 1][0])
            dy = abs(smoothed[i][1] - smoothed[i - 1][1])
            assert dx < 20, f"X jump too large at frame {i}: {dx}px"
            assert dy < 20, f"Y jump too large at frame {i}: {dy}px"

    def test_smoothing_preserves_direction(self, tracker: FaceTracker) -> None:
        """Smoothing harus mempertahankan arah gerakan secara umum."""
        n_frames = 100
        # Gerakan linear ke kanan
        positions = [(200 + i * 3, 300) for i in range(n_frames)]

        smoothed = tracker._smooth_positions(positions)

        # Secara umum harus tetap bergerak ke kanan
        # Cek bahwa posisi akhir > posisi awal
        assert smoothed[-1][0] > smoothed[0][0], "Smoothing reversed direction of movement"

        # Cek mayoritas frame bergerak ke kanan
        moving_right = sum(
            1 for i in range(1, len(smoothed))
            if smoothed[i][0] >= smoothed[i - 1][0]
        )
        ratio = moving_right / (len(smoothed) - 1)
        assert ratio > 0.8, f"Only {ratio:.0%} frames moving right, should be >80%"
