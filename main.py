"""
Cliping Video V1 — Entry Point.

Tool otomatis untuk memotong video panjang menjadi short-form viral clips
(9:16 vertical) yang siap diupload ke TikTok, Instagram Reels, dan YouTube Shorts.

Usage:
    uv run main.py
    uv run main.py --url "https://youtube.com/watch?v=..." --style "Clean White"
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import config
from services.youtube_downloader import YouTubeDownloader
from services.whisper_transcriber import WhisperTranscriber
from services.ai_selector import AISelector
from services.face_tracker import FaceTracker
from services.video_processor import VideoProcessor
from services.caption_maker import CaptionMaker, load_style
from services.thumbnail_maker import ThumbnailMaker

# ─── Logging Setup ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cliping")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="🎬 Cliping Video V1 — Generate viral short-form clips dari video YouTube",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh:
  uv run main.py --url "https://youtube.com/watch?v=abc123"
  uv run main.py --url "https://youtube.com/watch?v=abc123" --style "Clean White"
  uv run main.py --url "https://youtube.com/watch?v=abc123" --max-clips 3 --min-score 70
        """,
    )

    parser.add_argument(
        "--url",
        type=str,
        default=config.YOUTUBE_URL,
        help="URL video YouTube (required)",
    )
    parser.add_argument(
        "--style",
        type=str,
        default=config.CAPTION_STYLE,
        help=f"Caption style (default: {config.CAPTION_STYLE})",
    )
    parser.add_argument(
        "--whisper-model",
        type=str,
        default=config.WHISPER_MODEL,
        help=f"Whisper model: tiny/base/small/medium/large (default: {config.WHISPER_MODEL})",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=config.WHISPER_LANGUAGE,
        help="Bahasa transkripsi (default: auto-detect, e.g., 'id', 'en')",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=config.MIN_SCORE,
        help=f"Skor minimum untuk clip (default: {config.MIN_SCORE})",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=config.MAX_CLIPS,
        help=f"Jumlah maksimum clip (default: {config.MAX_CLIPS})",
    )
    parser.add_argument(
        "--min-duration",
        type=int,
        default=config.MIN_CLIP_DURATION,
        help=f"Durasi minimum clip dalam detik (default: {config.MIN_CLIP_DURATION})",
    )
    parser.add_argument(
        "--max-duration",
        type=int,
        default=config.MAX_CLIP_DURATION,
        help=f"Durasi maksimum clip dalam detik (default: {config.MAX_CLIP_DURATION})",
    )

    args = parser.parse_args()

    if not args.url:
        parser.error("❌ URL video YouTube diperlukan! Gunakan --url <URL>")

    return args


def main() -> None:
    """Main pipeline execution."""
    args = parse_args()
    start_time = time.time()

    print()
    print("=" * 60)
    print("  🎬 Cliping Video V1 — Viral Clip Generator")
    print("=" * 60)
    print(f"  📎 URL: {args.url}")
    print(f"  🎨 Caption Style: {args.style}")
    print(f"  🎙️ Whisper Model: {args.whisper_model}")
    print(f"  📊 Min Score: {args.min_score} | Max Clips: {args.max_clips}")
    print(f"  ⏱️ Duration: {args.min_duration}-{args.max_duration}s")
    print("=" * 60)
    print()

    # Ensure directories exist
    config.ensure_directories()

    try:
        # ─── Step 1: Download Video ──────────────────────────────────────
        print("📥 Step 1/6: Downloading video...")
        downloader = YouTubeDownloader(output_dir=config.TEMP_DIR)
        video_info = downloader.download(args.url)

        video_path = video_info["video_path"]
        video_id = video_info["video_id"]
        logger.info(f"Video: {video_info['title']} ({video_info['duration']}s)")

        # ─── Step 2: Transcribe ──────────────────────────────────────────
        print("\n🎙️ Step 2/6: Transcribing audio...")
        transcriber = WhisperTranscriber(
            model_name=args.whisper_model,
            language=args.language,
            temp_dir=config.TEMP_DIR,
        )
        transcript = transcriber.transcribe(video_path)

        segments = transcript["segments"]
        logger.info(
            f"Transcript: {len(segments)} segments, "
            f"language={transcript['language']}"
        )

        # ─── Step 3: AI Selection ───────────────────────────────────────
        print("\n🤖 Step 3/6: AI selecting viral moments...")

        if not config.GEMINI_API_KEY:
            logger.error(
                "❌ GEMINI_API_KEY not set! "
                "Set environment variable: export GEMINI_API_KEY=..."
            )
            sys.exit(1)

        selector = AISelector(
            api_key=config.GEMINI_API_KEY,
            model=config.AI_MODEL,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            min_score=args.min_score,
            max_clips=args.max_clips,
        )
        candidates = selector.select_clips(segments, transcript["text"])

        if not candidates:
            logger.warning("⚠️ No clips found with sufficient score. Try lowering --min-score.")
            sys.exit(0)

        logger.info(f"Selected {len(candidates)} clips:")
        for i, clip in enumerate(candidates, 1):
            logger.info(
                f"  {i}. \"{clip.title}\" — Score: {clip.score}, "
                f"Duration: {clip.duration:.1f}s "
                f"({clip.start_time:.1f}s - {clip.end_time:.1f}s)"
            )

        # ─── Step 4: Face Tracking ──────────────────────────────────────
        print("\n👤 Step 4/6: Tracking faces for 9:16 crop...")
        tracker = FaceTracker(
            detection_confidence=config.FACE_DETECTION_CONFIDENCE,
            smoothing_window=config.SMOOTHING_WINDOW,
        )
        crop_regions = tracker.track_faces(video_path)

        # ─── Step 5: Process & Crop Video ───────────────────────────────
        print("\n🎞️ Step 5/6: Processing clips...")
        processor = VideoProcessor(
            target_resolution=config.TARGET_RESOLUTION,
            target_fps=config.TARGET_FPS,
            output_dir=config.TEMP_DIR,  # Temp output, nanti ditambah caption
        )

        # ─── Step 6: Add Captions ───────────────────────────────────────
        print("\n📝 Step 6/6: Adding captions...")
        caption_style = load_style(args.style, config.STYLES_DIR)
        captioner = CaptionMaker(
            style=caption_style,
            styles_dir=config.STYLES_DIR,
            max_words=config.CAPTION_MAX_WORDS,
        )
        thumb_maker = ThumbnailMaker(style=caption_style)

        output_files: list[Path] = []

        for i, clip in enumerate(candidates, 1):
            clip_filename = f"clip_{i}_{clip.score}pts_{video_id}.mp4"
            temp_clip_filename = f"temp_clip_{i}.mp4"

            logger.info(f"\n🎬 Processing clip {i}/{len(candidates)}: {clip.title}")

            # Step 5: Crop & resize
            temp_clip_path = processor.process_clip(
                video_path=video_path,
                crop_regions=crop_regions,
                start_time=clip.start_time,
                end_time=clip.end_time,
                output_filename=temp_clip_filename,
            )

            # Step 6: Add captions
            # Dapatkan words untuk clip ini
            clip_words = transcriber.get_words_in_range(
                segments, clip.start_time, clip.end_time
            )
            words_dicts = [w.to_dict() for w in clip_words]

            final_output = config.OUTPUT_DIR / clip_filename
            captioner.add_captions(
                video_path=temp_clip_path,
                words=words_dicts,
                output_path=final_output,
                clip_start_time=clip.start_time,
            )

            # Step 7: Create Thumbnail
            thumb_filename = f"thumb_{i}_{video_id}.jpg"
            thumb_path = config.THUMBNAILS_DIR / thumb_filename
            thumb_maker.create_thumbnail(
                video_path=final_output,
                hook_text=clip.title,  # Gunakan title sebagai hook di thumbnail
                output_path=thumb_path
            )

            # Cleanup temp clip
            if temp_clip_path.exists():
                temp_clip_path.unlink()

            output_files.append(final_output)

        # ─── Summary ─────────────────────────────────────────────────────
        elapsed = time.time() - start_time
        total_size = sum(f.stat().st_size for f in output_files if f.exists())
        total_size_mb = total_size / (1024 * 1024)

        print()
        print("=" * 60)
        print(f"  📁 Location: {config.OUTPUT_DIR.resolve()}")
        print(f"  🎨 Caption Style: {args.style}")
        print()
        print("  🎬 Generated Clips:")
        for f in output_files:
            if f.exists():
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"    - {f.name} ({size_mb:.2f} MB)")
        print()
        print(f"  📦 Total Size: {total_size_mb:.2f} MB")
        print(f"  ⏱️ Total Time: {elapsed:.1f}s")
        print()
        print("  ✅ Done! Enjoy your viral clips! 🚀")
        print("=" * 60)
        print()

    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user. Cleaning up...")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
