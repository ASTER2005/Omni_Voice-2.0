"""
Brain/Vision_Engine/vision.py
Visual perception module: screen capture & image analysis via ModelManager.
Feeds visual context into the Processing Layer (IntelligenceCore).
"""

import io
from pathlib import Path
from typing import Optional

from Brain.Model_Manager import ModelManager
from Brain.schemas import ComplexityLevel


class VisionEngine:
    """
    Captures screenshots or reads image files and extracts structured
    visual context using the multimodal ModelManager tier.
    """

    def __init__(self, model_manager: Optional[ModelManager] = None):
        self.model_manager = model_manager or ModelManager()

    def capture_screen_bytes(self) -> Optional[bytes]:
        """
        Captures the current primary screen as PNG bytes.
        Returns None if screen capture is unavailable in the environment.
        """
        try:
            from PIL import ImageGrab

            img = ImageGrab.grab()
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:
            return None

    def analyze(
        self,
        query: str,
        image_path: Optional[str] = None,
        capture_screen: bool = False,
    ) -> str:
        """
        Analyzes an image file or live screenshot and returns a concise
        description/answer for the Processing Layer.
        """
        image_bytes: Optional[bytes] = None
        if image_path and Path(image_path).exists():
            image_bytes = Path(image_path).read_bytes()
        elif capture_screen:
            image_bytes = self.capture_screen_bytes()

        if image_bytes is None:
            return "No image or screen capture was available to analyze."

        res = self.model_manager.generate(
            prompt=f"Analyze this image to answer: {query}",
            complexity=ComplexityLevel.VISION,
            image_bytes=image_bytes,
        )
        return res.get("text", "Unable to analyze visual input.")
