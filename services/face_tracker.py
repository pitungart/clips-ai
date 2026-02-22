"""
Face Tracker Service.

Deteksi dan tracking wajah menggunakan MediaPipe Tasks API untuk menentukan
crop region optimal format 9:16. Wajah selalu di-center secara smooth.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

logger = logging.getLogger(__name__)

# Path ke model file
MODEL_PATH = Path(__file__).parent.parent / "models" / "blaze_face_short_range.tflite"


@dataclass
class CropRegion:
    """Region crop untuk satu frame."""

    x: int  # Top-left x
    y: int  # Top-left y
    width: int  # Lebar crop
    height: int  # Tinggi crop

    @property
    def center_x(self) -> int:
        return self.x + self.width // 2

    @property
    def center_y(self) -> int:
        return self.y + self.height // 2

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


class FaceTracker:
    """Face detection & tracking untuk auto-crop 9:16 vertikal."""

    def __init__(
        self,
        detection_confidence: float = 0.5,
        smoothing_window: int = 15,
        target_aspect_ratio: tuple[int, int] = (9, 16),
    ) -> None:
        """
        Inisialisasi face tracker.

        Args:
            detection_confidence: Minimum confidence untuk face detection.
            smoothing_window: Jumlah frame untuk smoothing posisi crop.
            target_aspect_ratio: Aspect ratio target (width, height).
        """
        self.detection_confidence = detection_confidence
        self.smoothing_window = smoothing_window
        self.target_aspect_ratio = target_aspect_ratio

    def _create_detector(self) -> vision.FaceDetector:
        """Create MediaPipe FaceDetector instance."""
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Face detection model not found at {MODEL_PATH}. "
                "Download from: https://storage.googleapis.com/mediapipe-models/"
                "face_detector/blaze_face_short_range/float16/latest/"
                "blaze_face_short_range.tflite"
            )

        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            min_detection_confidence=self.detection_confidence,
        )
        return vision.FaceDetector.create_from_options(options)

    def track_faces(self, video_path: Path) -> list[CropRegion]:
        """
        Track wajah di seluruh video dan tentukan crop regions.

        Args:
            video_path: Path ke file video.

        Returns:
            List CropRegion, satu per frame.
        """
        logger.info(f"👤 Tracking faces in: {video_path.name}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        logger.info(
            f"  📐 Video: {frame_width}x{frame_height}, "
            f"{total_frames} frames, {fps:.1f} FPS"
        )

        # Hitung crop dimensions
        crop_width, crop_height = self._calculate_crop_size(
            frame_width, frame_height
        )

        # Detect faces frame by frame
        raw_positions: list[tuple[int, int] | None] = []

        detector = self._create_detector()

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Convert BGR to RGB untuk MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            results = detector.detect(mp_image)

            face_center = self._get_primary_face_center(
                results, frame_width, frame_height
            )
            raw_positions.append(face_center)

            frame_idx += 1
            if frame_idx % 100 == 0:
                detected = sum(1 for p in raw_positions if p is not None)
                logger.info(
                    f"  👤 Frame {frame_idx}/{total_frames} "
                    f"(detected: {detected}/{frame_idx})"
                )

        cap.release()
        detector.close()

        # Fill gaps (frames tanpa face detection)
        filled_positions = self._fill_gaps(raw_positions, frame_width, frame_height)

        # Smooth posisi crop untuk menghindari jitter
        smoothed_positions = self._smooth_positions(filled_positions)

        # Convert ke CropRegions
        crop_regions = self._positions_to_crop_regions(
            smoothed_positions, crop_width, crop_height, frame_width, frame_height
        )

        detected_count = sum(1 for p in raw_positions if p is not None)
        logger.info(
            f"✅ Face tracking complete: {detected_count}/{total_frames} frames detected"
        )

        return crop_regions

    def _calculate_crop_size(
        self, frame_width: int, frame_height: int,
    ) -> tuple[int, int]:
        """Hitung ukuran crop optimal untuk aspect ratio target."""
        target_w, target_h = self.target_aspect_ratio

        # Hitung crop yang maximize area tapi tetap dalam aspect ratio
        crop_height = frame_height
        crop_width = int(crop_height * target_w / target_h)

        if crop_width > frame_width:
            crop_width = frame_width
            crop_height = int(crop_width * target_h / target_w)

        return crop_width, crop_height

    def _get_primary_face_center(
        self,
        results: vision.FaceDetectorResult,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int] | None:
        """Dapatkan center wajah utama (terbesar)."""
        if not results.detections:
            return None

        # Pilih wajah terbesar (biasanya speaker utama)
        largest_face = None
        largest_area = 0

        for detection in results.detections:
            bbox = detection.bounding_box
            area = bbox.width * bbox.height
            if area > largest_area:
                largest_area = area
                largest_face = bbox

        if largest_face is None:
            return None

        # Bounding box sudah dalam pixel coordinates di Tasks API
        center_x = largest_face.origin_x + largest_face.width // 2
        center_y = largest_face.origin_y + largest_face.height // 2

        return (center_x, center_y)

    def _fill_gaps(
        self,
        positions: list[tuple[int, int] | None],
        frame_width: int,
        frame_height: int,
    ) -> list[tuple[int, int]]:
        """
        Isi frame tanpa face detection menggunakan linear interpolation.
        """
        n = len(positions)
        if n == 0:
            return []

        default_center = (frame_width // 2, frame_height // 2)
        
        # Cari indices yang ada deteksi
        indices = [i for i, p in enumerate(positions) if p is not None]
        
        if not indices:
            return [default_center] * n

        xs = np.array([positions[i][0] for i in indices])
        ys = np.array([positions[i][1] for i in indices])
        
        all_indices = np.arange(n)
        
        # Interpolasi linear untuk x dan y
        filled_x = np.interp(all_indices, indices, xs)
        filled_y = np.interp(all_indices, indices, ys)
        
        return [(int(x), int(y)) for x, y in zip(filled_x, filled_y)]

    def _smooth_positions(
        self, positions: list[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        """
        Smooth posisi crop menggunakan Gaussian smoothing dan inertia (deadzone).
        """
        if len(positions) <= 1:
            return positions

        xs = np.array([p[0] for p in positions], dtype=np.float64)
        ys = np.array([p[1] for p in positions], dtype=np.float64)

        # 1. Gaussian Smoothing (lebih smooth daripada Moving Average)
        window = self.smoothing_window
        if window % 2 == 0:
            window += 1  # Harus ganjil
        
        sigma = window / 4.0
        kernel_range = np.linspace(-(window // 2), window // 2, window)
        kernel = np.exp(-0.5 * (kernel_range / sigma) ** 2)
        kernel /= kernel.sum()

        xs_smooth = np.convolve(xs, kernel, mode="same")
        ys_smooth = np.convolve(ys, kernel, mode="same")

        # 2. Apply Inertia / Deadzone (Hysteresis)
        # Menghindari gerakan kamera jika geseran sangat kecil
        final_positions = []
        curr_x, curr_y = xs_smooth[0], ys_smooth[0]
        
        deadzone = 15  # Pixel radius
        max_speed = 10  # Max pixel per frame movement
        
        for tx, ty in zip(xs_smooth, ys_smooth):
            dx = tx - curr_x
            dy = ty - curr_y
            dist = np.sqrt(dx**2 + dy**2)
            
            if dist > deadzone:
                # Gerakkan kamera tapi dibatasi kecepatannya agar smooth
                move_ratio = min(1.0, max_speed / dist)
                curr_x += dx * move_ratio * 0.1  # 0.1 factor for additional damping
                curr_y += dy * move_ratio * 0.1
            
            final_positions.append((int(curr_x), int(curr_y)))

        return final_positions

    def _positions_to_crop_regions(
        self,
        positions: list[tuple[int, int]],
        crop_width: int,
        crop_height: int,
        frame_width: int,
        frame_height: int,
    ) -> list[CropRegion]:
        """Convert center positions ke CropRegion objects, clamped ke frame bounds."""
        regions: list[CropRegion] = []

        for cx, cy in positions:
            # Center crop di posisi wajah
            x = cx - crop_width // 2
            y = cy - crop_height // 2

            # Clamp ke frame boundaries
            x = max(0, min(x, frame_width - crop_width))
            y = max(0, min(y, frame_height - crop_height))

            regions.append(CropRegion(x=x, y=y, width=crop_width, height=crop_height))

        return regions
