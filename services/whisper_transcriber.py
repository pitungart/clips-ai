"""
Whisper Transcriber Service.

Mengekstrak audio dari video dan menjalankan OpenAI Whisper
untuk mendapatkan transkrip dengan word-level timestamps.
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import whisper

logger = logging.getLogger(__name__)


class TranscriptWord:
    """Representasi satu kata dalam transkrip."""

    def __init__(self, word: str, start: float, end: float) -> None:
        self.word = word.strip()
        self.start = start
        self.end = end

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "start": self.start,
            "end": self.end,
        }

    def __repr__(self) -> str:
        return f"TranscriptWord('{self.word}', {self.start:.2f}-{self.end:.2f})"


class TranscriptSegment:
    """Representasi satu segmen (kalimat/baris) dalam transkrip."""

    def __init__(
        self,
        text: str,
        start: float,
        end: float,
        words: list[TranscriptWord],
    ) -> None:
        self.text = text.strip()
        self.start = start
        self.end = end
        self.words = words

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "words": [w.to_dict() for w in self.words],
        }

    def __repr__(self) -> str:
        return f"TranscriptSegment('{self.text[:50]}...', {self.start:.2f}-{self.end:.2f})"


class WhisperTranscriber:
    """Transkripsi audio menggunakan OpenAI Whisper."""

    def __init__(
        self,
        model_name: str = "base",
        language: str | None = None,
        temp_dir: Path | None = None,
    ) -> None:
        """
        Inisialisasi transcriber.

        Args:
            model_name: Nama model Whisper (tiny/base/small/medium/large).
            language: Kode bahasa (None=auto-detect, "id"=Indonesian, "en"=English).
            temp_dir: Directory untuk file temporary.
        """
        self.model_name = model_name
        self.language = language
        self.temp_dir = temp_dir or Path("temp")
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"🔄 Loading Whisper model: {model_name}")
        self.model = whisper.load_model(model_name)
        logger.info(f"✅ Whisper model '{model_name}' loaded")

    def transcribe(self, video_path: Path) -> dict[str, Any]:
        """
        Transkripsi video/audio file.

        Args:
            video_path: Path ke file video/audio.

        Returns:
            Dictionary berisi:
                - text: Teks lengkap transkrip
                - language: Bahasa yang terdeteksi
                - segments: List TranscriptSegment dengan word-level timestamps
                - duration: Durasi total audio (detik)
        """
        logger.info(f"🎙️ Transcribing: {video_path.name}")

        try:
            # Jalankan Whisper dengan word timestamps
            options = {
                "word_timestamps": True,
                "verbose": False,
            }
            if self.language:
                options["language"] = self.language

            result = self.model.transcribe(str(video_path), **options)

            # Parse segments dan words
            segments = self._parse_segments(result.get("segments", []))
            detected_language = result.get("language", "unknown")

            transcript_result = {
                "text": result.get("text", "").strip(),
                "language": detected_language,
                "segments": segments,
                "raw_segments": result.get("segments", []),
                "duration": self._get_total_duration(segments),
            }

            total_words = sum(len(s.words) for s in segments)
            logger.info(
                f"✅ Transcription complete: {len(segments)} segments, "
                f"{total_words} words, language={detected_language}"
            )

            return transcript_result

        except Exception as e:
            logger.error(f"❌ Transcription failed: {e}")
            raise

    def _parse_segments(
        self, raw_segments: list[dict],
    ) -> list[TranscriptSegment]:
        """Parse raw Whisper segments ke TranscriptSegment objects."""
        segments: list[TranscriptSegment] = []

        for seg in raw_segments:
            words: list[TranscriptWord] = []

            for w in seg.get("words", []):
                word = TranscriptWord(
                    word=w.get("word", ""),
                    start=w.get("start", 0.0),
                    end=w.get("end", 0.0),
                )
                words.append(word)

            segment = TranscriptSegment(
                text=seg.get("text", "").strip(),
                start=seg.get("start", 0.0),
                end=seg.get("end", 0.0),
                words=words,
            )
            segments.append(segment)

        return segments

    def _get_total_duration(self, segments: list[TranscriptSegment]) -> float:
        """Hitung total durasi dari segments."""
        if not segments:
            return 0.0
        return segments[-1].end

    def get_text_in_range(
        self,
        segments: list[TranscriptSegment],
        start_time: float,
        end_time: float,
    ) -> str:
        """
        Dapatkan teks transkrip dalam range waktu tertentu.

        Args:
            segments: List TranscriptSegment.
            start_time: Waktu mulai (detik).
            end_time: Waktu selesai (detik).

        Returns:
            Teks yang ada dalam range waktu tersebut.
        """
        texts: list[str] = []
        for seg in segments:
            if seg.start >= start_time and seg.end <= end_time:
                texts.append(seg.text)
            elif seg.start < end_time and seg.end > start_time:
                # Segment partially overlaps — ambil words yang ada di range
                for word in seg.words:
                    if word.start >= start_time and word.end <= end_time:
                        texts.append(word.word)
        return " ".join(texts)

    def get_words_in_range(
        self,
        segments: list[TranscriptSegment],
        start_time: float,
        end_time: float,
    ) -> list[TranscriptWord]:
        """
        Dapatkan list words dalam range waktu tertentu.

        Args:
            segments: List TranscriptSegment.
            start_time: Waktu mulai (detik).
            end_time: Waktu selesai (detik).

        Returns:
            List TranscriptWord dalam range tersebut.
        """
        words: list[TranscriptWord] = []
        for seg in segments:
            for word in seg.words:
                if word.start >= start_time and word.start < end_time:
                    words.append(word)
        return words
