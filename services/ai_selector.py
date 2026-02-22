"""
AI Selector Service.

Menganalisis transkrip menggunakan LLM dan memberikan skor viralitas
pada setiap segmen. Segmen dengan skor tertinggi dipilih sebagai clip.
"""

import json
import logging
import re
from dataclasses import dataclass

from google import genai
from google.genai import types
logger = logging.getLogger(__name__)


@dataclass
class ClipCandidate:
    """Kandidat clip yang dipilih oleh AI."""

    start_time: float
    end_time: float
    score: int  # 0-100
    title: str
    reason: str
    hook: str  # Kalimat pembuka yang menarik
    transcript_text: str

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_dict(self) -> dict:
        return {
            "start_time": self.start_time,
            "end_time": self.end_time,
            "score": self.score,
            "title": self.title,
            "reason": self.reason,
            "hook": self.hook,
            "transcript_text": self.transcript_text,
            "duration": self.duration,
        }


SYSTEM_PROMPT = """Kamu adalah seorang ahli konten viral Media Sosial (TikTok, Instagram Reels, YouTube Shorts).
Tugasmu adalah menganalisis transkrip video dan memilih momen paling 'EPIC' dan 'VIRAL' untuk dijadikan short clip.

KRITERIA SCORING (0-100):
1. **Hook Strength (0-30)**: Apakah 3 detik pertama sangat memancing rasa penasaran?
2. **Emotional/Impact (0-30)**: Apakah ada pernyataan yang berani, lucu, atau sangat informatif?
3. **Natural Ending (0-20)**: Apakah clip berhenti di saat yang pas (tidak menggantung)?
4. **Shareability (0-20)**: Seberapa besar kemungkinan orang membagikan clip ini?

ATURAN BAHASA & KUALITAS:
- Gunakan Bahasa Indonesia yang sangat natural, menarik, dan 'clickworthy' (seperti gaya Yudist Ardhana atau Deddy Corbuzier).
- JANGAN gunakan bahasa formal yang kaku. Gunakan gaya bahasa yang provokatif tapi tetap relevan dengan isi.
- **Hook**: Kalimat pertama yang diucapkan di clip harus sangat kuat.
- **Title**: Harus singkat (max 10 kata), menggunakan huruf kapital di awal kata penting, dan membangkitkan rasa ingin tahu (curiosity gap).
- Durasi clip wajib antara {min_duration}-{max_duration} detik.
- Maksimal {max_clips} clip.

FORMAT OUTPUT (Wajib JSON Array):
[
  {{
    "start_time": <float detik>,
    "end_time": <float detik>,
    "score": <int 0-100>,
    "title": "<Judul Viral yang Bombastis>",
    "hook": "<Kalimat Hook di Thumbnail>",
    "reason": "<Analisis singkat viralitas>"
  }}
]

HANYA berikan JSON, tanpa penjelasan pembuka/penutup."""


class AISelector:
    """AI-powered clip selector menggunakan LLM."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        min_duration: int = 15,
        max_duration: int = 60,
        min_score: int = 50,
        max_clips: int = 5,
    ) -> None:
        """
        Inisialisasi AI Selector.

        Args:
            api_key: Gemini API key.
            model: Model LLM yang digunakan.
            min_duration: Durasi minimum clip (detik).
            max_duration: Durasi maksimum clip (detik).
            min_score: Skor minimum agar clip diproses.
            max_clips: Maksimum jumlah clip.
        """
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.min_score = min_score
        self.max_clips = max_clips

    def select_clips(
        self,
        segments: list,
        full_text: str,
    ) -> list[ClipCandidate]:
        """
        Analisis transkrip dan pilih momen terbaik untuk clip.

        Args:
            segments: List TranscriptSegment dari Whisper.
            full_text: Teks lengkap transkrip.

        Returns:
            List ClipCandidate yang terpilih, sorted by score (desc).
        """
        logger.info("🤖 AI analyzing transcript for viral moments...")

        # Format transkrip dengan timestamps untuk LLM
        formatted_transcript = self._format_transcript(segments)

        # Kirim ke LLM
        system_prompt = SYSTEM_PROMPT.format(
            min_duration=self.min_duration,
            max_duration=self.max_duration,
            max_clips=self.max_clips,
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=f"Berikut transkrip video dengan timestamps:\n\n{formatted_transcript}",
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                    response_mime_type="application/json",
                ),
            )

            # Parse response
            content = response.text
            candidates = self._parse_response(content, segments)

            # Filter berdasarkan skor minimum
            candidates = [c for c in candidates if c.score >= self.min_score]

            # Sort by score (tertinggi dulu) dan limit
            candidates.sort(key=lambda c: c.score, reverse=True)
            candidates = candidates[: self.max_clips]

            logger.info(
                f"✅ AI selected {len(candidates)} clips "
                f"(scores: {[c.score for c in candidates]})"
            )

            return candidates

        except Exception as e:
            logger.error(f"❌ AI selection failed: {e}")
            raise

    def _format_transcript(self, segments: list) -> str:
        """Format transkrip dengan timestamps untuk dikirim ke LLM."""
        lines: list[str] = []
        for seg in segments:
            start = self._format_time(seg.start)
            end = self._format_time(seg.end)
            lines.append(f"[{start} → {end}] {seg.text}")
        return "\n".join(lines)

    def _format_time(self, seconds: float) -> str:
        """Format detik ke string float murni (misal: 12.50)."""
        return f"{seconds:.2f}"

    def _parse_response(
        self, content: str, segments: list,
    ) -> list[ClipCandidate]:
        """Parse response JSON dari LLM ke ClipCandidate objects."""
        try:
            # Clean up potential markdown formatting from LLM response
            content = content.replace("```json", "").replace("```", "").strip()
            
            # Fix unquoted MM:SS timestamps from LLM by explicitly quoting them before JSON parse
            content = re.sub(r'(?<!")\b(\d+:\d+(?:\.\d+)?)\b(?!")', r'"\1"', content)

            data = json.loads(content)

            # Handle jika LLM membungkus dalam object
            if isinstance(data, dict):
                # Cari key yang berisi array
                for key in ["clips", "results", "segments", "data"]:
                    if key in data and isinstance(data[key], list):
                        data = data[key]
                        break
                else:
                    # Jika tidak ada key standar, cari list pertama
                    for value in data.values():
                        if isinstance(value, list):
                            data = value
                            break

            if not isinstance(data, list):
                logger.warning("⚠️ AI response is not a list, returning empty")
                return []

            def parse_time(val) -> float:
                if isinstance(val, str) and ":" in val:
                    parts = val.split(":")
                    try:
                        if len(parts) == 2:
                            return float(parts[0]) * 60 + float(parts[1])
                        elif len(parts) == 3:
                            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
                    except ValueError:
                        pass
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return 0.0

            candidates: list[ClipCandidate] = []
            for item in data:
                start_val = parse_time(item.get("start_time", 0))
                end_val = parse_time(item.get("end_time", 0))

                # Cari teks transkrip untuk range ini
                transcript_text = self._get_transcript_text(
                    segments,
                    start_val,
                    end_val,
                )

                candidate = ClipCandidate(
                    start_time=start_val,
                    end_time=end_val,
                    score=int(item.get("score", 0)),
                    title=item.get("title", "Untitled"),
                    reason=item.get("reason", ""),
                    hook=item.get("hook", ""),
                    transcript_text=transcript_text,
                )

                # Validasi durasi
                if self.min_duration <= candidate.duration <= self.max_duration:
                    candidates.append(candidate)
                else:
                    logger.warning(
                        f"⚠️ Clip '{candidate.title}' skipped: "
                        f"duration {candidate.duration:.1f}s "
                        f"(range: {self.min_duration}-{self.max_duration}s)"
                    )

            return candidates

        except json.JSONDecodeError as e:
            logger.error(f"❌ Failed to parse AI response as JSON: {e}")
            logger.error(f"Raw response: {content}")
            return []

    def _get_transcript_text(
        self, segments: list, start: float, end: float,
    ) -> str:
        """Ambil teks transkrip dalam range waktu tertentu."""
        texts: list[str] = []
        for seg in segments:
            if seg.start >= start and seg.end <= end:
                texts.append(seg.text)
            elif seg.start < end and seg.end > start:
                texts.append(seg.text)
        return " ".join(texts)
