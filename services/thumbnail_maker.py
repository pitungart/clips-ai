"""
Thumbnail Maker Service — Premium Edition.

Membuat thumbnail viral dengan layout yang seimbang, tipografi yang kuat, 
dan komposisi warna yang 'click-worthy' (Gold & White).
"""

import logging
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from services.caption_maker import CaptionStyle

logger = logging.getLogger(__name__)

class ThumbnailMaker:
    """Membuat thumbnail viral kelas dunia dengan hooks yang menarik."""

    def __init__(self, style: CaptionStyle | None = None) -> None:
        self.style = style or CaptionStyle.default()

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """Load premium font (Helvetica Neue) atau fallback."""
        # Gunakan Helvetica Neue Bold untuk kesan premium
        paths = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        ]
        
        for path in paths:
            try:
                # Coba load bold version
                return ImageFont.truetype(path, size, index=0)
            except:
                continue
        return ImageFont.load_default()

    def create_thumbnail(
        self,
        video_path: Path,
        hook_text: str,
        output_path: Path,
        frame_time: float = 1.0,
    ) -> Path:
        """Buat thumbnail dengan komposisi GOLD & WHITE yang elegan."""
        logger.info(f"🖼️ Creating premium thumbnail: {output_path.name}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        cap.set(cv2.CAP_PROP_POS_MSEC, frame_time * 1000)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            cap = cv2.VideoCapture(str(video_path))
            ret, frame = cap.read()
            cap.release()

        # Processing dengan PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        width, height = img.size
        
        # 1. Overlay Vignette & Contrast (Premium Look)
        # Tambahkan sedikit kontras dan kecerahan
        overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
        draw_ov = ImageDraw.Draw(overlay)
        
        # Gradient gelap dari bawah ke atas agar hook terbaca jelas
        for y in range(int(height * 0.4), height):
            alpha = int(((y - height * 0.4) / (height * 0.6)) * 230)
            draw_ov.line([(0, y), (width, y)], fill=(0, 0, 0, alpha))
        
        img = Image.alpha_composite(img.convert('RGBA'), overlay)
        draw = ImageDraw.Draw(img)

        # 2. Typography Logic
        # Force Uppercase & Clean text
        clean_text = re.sub(r'[^\w\s!]', '', hook_text).strip().upper()
        words = clean_text.split()
        
        # Smart line splitting (Maksimal 3-4 kata per baris agar besar)
        lines = []
        if len(words) > 4:
            mid = len(words) // 2
            lines = [" ".join(words[:mid]), " ".join(words[mid:])]
        else:
            lines = [" ".join(words)]

        # Massive Font Size for Viral Impact
        font_size = width // 7 
        font = self._get_font(font_size)
        ascent, descent = font.getmetrics()
        line_height = ascent + descent
        
        # 3. Draw Hook Text
        line_spacing = 50
        total_h = (len(lines) * line_height) + (len(lines) - 1) * line_spacing
        y_cursor = height - total_h - 250 # Padding from bottom
        
        for i, line in enumerate(lines):
            # Calculate width
            w_bbox = draw.textbbox((0, 0), line, font=font)
            w = w_bbox[2] - w_bbox[0]
            x_cursor = (width - w) // 2
            
            is_last = (i == len(lines)-1)
            
            if is_last:
                # PREMIUM HIGHLIGHT PILL
                pad_x, pad_y = 40, 25
                draw.rounded_rectangle(
                    [x_cursor - pad_x, y_cursor - pad_y, x_cursor + w + pad_x, y_cursor + line_height + pad_y],
                    fill=(255, 215, 0),
                    radius=20
                )
                txt_color = (0, 0, 0)
                stroke_w = 0
            else:
                txt_color = (255, 255, 255)
                stroke_w = 5 # Thick outline for readability
                
            # Draw with Outline and Shadow
            if stroke_w > 0:
                draw.text((x_cursor, y_cursor), line, font=font, fill=txt_color, 
                         stroke_width=stroke_w, stroke_fill=(0, 0, 0))
            else:
                draw.text((x_cursor, y_cursor), line, font=font, fill=txt_color)
                
            y_cursor += line_height + line_spacing

        # Final conversion and save
        img.convert('RGB').save(output_path, quality=95)
        logger.info(f"✅ Premium thumbnail saved: {output_path}")
        return output_path
