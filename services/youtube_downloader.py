"""
YouTube Downloader Service.

Download video dari YouTube menggunakan yt-dlp.
Support berbagai resolusi, handle single video dan playlist.
"""

import logging
from pathlib import Path

import yt_dlp

logger = logging.getLogger(__name__)


class YouTubeDownloader:
    """Download video dari YouTube via yt-dlp."""

    def __init__(self, output_dir: Path, preferred_quality: str = "best") -> None:
        """
        Inisialisasi downloader.

        Args:
            output_dir: Directory untuk menyimpan video yang didownload.
            preferred_quality: Kualitas video yang diinginkan (best/1080p/720p/480p).
        """
        self.output_dir = output_dir
        self.preferred_quality = preferred_quality
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _get_format_string(self) -> str:
        """Dapatkan format string berdasarkan preferred quality."""
        quality_map = {
            "best": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "1080p": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
            "720p": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
            "480p": "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best",
        }
        return quality_map.get(self.preferred_quality, quality_map["best"])

    def _extract_video_id(self, url: str) -> str:
        """Ekstrak video ID dari URL YouTube."""
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)
            return info.get("id", "unknown")

    def download(self, url: str) -> dict:
        """
        Download video dari URL YouTube.

        Args:
            url: URL video YouTube.

        Returns:
            Dictionary berisi:
                - video_path: Path ke file video yang didownload
                - video_id: YouTube video ID
                - title: Judul video
                - duration: Durasi video (detik)
        """
        logger.info(f"📥 Downloading video: {url}")

        output_template = str(self.output_dir / "%(id)s.%(ext)s")

        ydl_opts = {
            "format": self._get_format_string(),
            "outtmpl": output_template,
            "merge_output_format": "mp4",
            "quiet": False,
            "no_warnings": False,
            "progress_hooks": [self._progress_hook],
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)

                video_id = info.get("id", "unknown")
                title = info.get("title", "Unknown")
                duration = info.get("duration", 0)

                # Cari file yang didownload
                video_path = self.output_dir / f"{video_id}.mp4"
                if not video_path.exists():
                    # Coba cari file lain dengan ID yang sama
                    candidates = list(self.output_dir.glob(f"{video_id}.*"))
                    if candidates:
                        video_path = candidates[0]
                    else:
                        raise FileNotFoundError(
                            f"Video file not found after download: {video_path}"
                        )

                result = {
                    "video_path": video_path,
                    "video_id": video_id,
                    "title": title,
                    "duration": duration,
                }

                logger.info(f"✅ Downloaded: {title} ({duration}s) → {video_path}")
                return result

        except yt_dlp.utils.DownloadError as e:
            logger.error(f"❌ Download failed: {e}")
            raise
        except Exception as e:
            logger.error(f"❌ Unexpected error during download: {e}")
            raise

    def _progress_hook(self, d: dict) -> None:
        """Hook untuk menampilkan progress download."""
        if d["status"] == "downloading":
            percent = d.get("_percent_str", "N/A")
            speed = d.get("_speed_str", "N/A")
            eta = d.get("_eta_str", "N/A")
            logger.info(f"  ⬇ {percent} | Speed: {speed} | ETA: {eta}")
        elif d["status"] == "finished":
            logger.info("  ✅ Download selesai, memproses...")

    def get_video_info(self, url: str) -> dict:
        """
        Dapatkan info video tanpa download.

        Args:
            url: URL video YouTube.

        Returns:
            Dictionary berisi info video (title, duration, id, dll).
        """
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)
            return {
                "video_id": info.get("id"),
                "title": info.get("title"),
                "duration": info.get("duration"),
                "description": info.get("description"),
                "channel": info.get("channel"),
                "view_count": info.get("view_count"),
            }
