"""
Video Processor Service.

Crop video ke region yang ditentukan face_tracker, resize ke target resolution,
dan encode dengan codec optimal (H.264) dengan audio sync.
"""

import logging
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Proses video: crop, resize, dan encode."""

    def __init__(
        self,
        target_resolution: tuple[int, int] = (1080, 1920),
        target_fps: int = 30,
        output_dir: Path | None = None,
    ) -> None:
        """
        Inisialisasi video processor.

        Args:
            target_resolution: Resolution output (width, height).
            target_fps: FPS output.
            output_dir: Directory output.
        """
        self.target_width, self.target_height = target_resolution
        self.target_fps = target_fps
        self.output_dir = output_dir or Path("clips")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def process_clip(
        self,
        video_path: Path,
        crop_regions: list,
        start_time: float,
        end_time: float,
        output_filename: str,
    ) -> Path:
        """
        Proses satu clip: crop, resize, encode dengan audio.

        Args:
            video_path: Path ke source video.
            crop_regions: List CropRegion dari face_tracker (per-frame).
            start_time: Waktu mulai clip (detik).
            end_time: Waktu selesai clip (detik).
            output_filename: Nama file output (e.g., 'clip_1_90pts_abc.mp4').

        Returns:
            Path ke file output.
        """
        logger.info(
            f"🎬 Processing clip: {output_filename} "
            f"({start_time:.1f}s - {end_time:.1f}s)"
        )

        output_path = self.output_dir / output_filename

        # Step 1: Crop & resize video menggunakan OpenCV
        temp_video = self._crop_and_resize(
            video_path, crop_regions, start_time, end_time
        )

        # Step 2: Gabungkan dengan audio menggunakan FFmpeg
        self._merge_audio(video_path, temp_video, output_path, start_time, end_time)

        # Cleanup temp
        if temp_video.exists():
            temp_video.unlink()

        file_size_mb = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"✅ Clip saved: {output_path} ({file_size_mb:.2f} MB)")

        return output_path

    def _crop_and_resize(
        self,
        video_path: Path,
        crop_regions: list,
        start_time: float,
        end_time: float,
    ) -> Path:
        """Crop dan resize video frame-by-frame."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        # Pastikan crop_regions cukup panjang
        total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Set posisi ke start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # Prepare output
        temp_path = Path(tempfile.mktemp(suffix=".mp4"))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # PENTING: Gunakan FPS asli dari source untuk menghindari drift sinkronisasi
        out = cv2.VideoWriter(
            str(temp_path),
            fourcc,
            fps,
            (self.target_width, self.target_height),
        )

        frame_idx = start_frame
        processed = 0

        while frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break

            # Dapatkan crop region untuk frame ini
            if frame_idx < len(crop_regions):
                region = crop_regions[frame_idx]
            elif crop_regions:
                region = crop_regions[-1]  # Gunakan region terakhir
            else:
                # Fallback: center crop
                h, w = frame.shape[:2]
                crop_h = h
                crop_w = int(crop_h * 9 / 16)
                if crop_w > w:
                    crop_w = w
                    crop_h = int(crop_w * 16 / 9)
                x = (w - crop_w) // 2
                y = (h - crop_h) // 2
                from services.face_tracker import CropRegion
                region = CropRegion(x=x, y=y, width=crop_w, height=crop_h)

            # Crop frame
            cropped = frame[
                region.y : region.y + region.height,
                region.x : region.x + region.width,
            ]

            # Resize ke target resolution
            resized = cv2.resize(
                cropped,
                (self.target_width, self.target_height),
                interpolation=cv2.INTER_LANCZOS4,
            )

            out.write(resized)
            frame_idx += 1
            processed += 1

            if processed % 100 == 0:
                logger.info(f"  🎞️ Processed {processed} frames...")

        cap.release()
        out.release()

        logger.info(f"  ✅ Cropped & resized {processed} frames")
        return temp_path

    def _merge_audio(
        self,
        source_video: Path,
        cropped_video: Path,
        output_path: Path,
        start_time: float,
        end_time: float,
    ) -> None:
        """Gabungkan cropped video dengan audio dari source menggunakan FFmpeg."""
        duration = end_time - start_time

        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(cropped_video),
            "-ss", str(start_time),
            "-t", str(duration),
            "-i", str(source_video),
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:v", "libx264",
            "-r", str(self.target_fps),
            "-preset", "medium",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-async", "1",
            "-movflags", "+faststart",
            "-shortest",
            str(output_path),
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            logger.info(f"  ✅ Audio merged successfully")
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ FFmpeg error: {e.stderr}")
            # Fallback: copy tanpa audio merge
            logger.warning("⚠️ Falling back to video without audio re-merge")
            self._encode_video_only(cropped_video, output_path)
        except FileNotFoundError:
            logger.error(
                "❌ FFmpeg not found! Install FFmpeg dan tambahkan ke PATH."
            )
            raise

    def _encode_video_only(self, input_path: Path, output_path: Path) -> None:
        """Encode video saja tanpa audio merge (fallback)."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(input_path),
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-movflags", "+faststart",
            str(output_path),
        ]

        subprocess.run(cmd, capture_output=True, text=True, check=True)
