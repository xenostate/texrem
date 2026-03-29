import cv2
import numpy as np
from PIL import Image
import easyocr
from simple_lama_inpainting import SimpleLama


class TextRemover:
    """Detects text in images using EasyOCR and removes it using LaMa inpainting."""

    def __init__(self, languages: list[str] | None = None, gpu: bool = True):
        self.languages = languages or ["en"]
        self.reader = easyocr.Reader(self.languages, gpu=gpu)
        self.lama = SimpleLama()

    def detect_text(
        self, image: np.ndarray, confidence_threshold: float = 0.2
    ) -> list[dict]:
        """Detect text regions in the image.

        Returns list of dicts with 'bbox', 'text', and 'confidence' keys.
        """
        results = self.reader.readtext(image)
        detections = []
        for bbox, text, confidence in results:
            if confidence >= confidence_threshold:
                detections.append(
                    {
                        "bbox": np.array(bbox, dtype=np.int32),
                        "text": text,
                        "confidence": confidence,
                    }
                )
        return detections

    def create_mask(
        self,
        image_shape: tuple,
        detections: list[dict],
        dilate_iterations: int = 3,
        dilate_kernel_size: int = 7,
    ) -> np.ndarray:
        """Create a binary mask covering all detected text regions."""
        mask = np.zeros(image_shape[:2], dtype=np.uint8)

        for det in detections:
            pts = det["bbox"].reshape((-1, 1, 2))
            cv2.fillPoly(mask, [det["bbox"]], 255)

        # Dilate to cover text edges and shadows
        kernel = np.ones(
            (dilate_kernel_size, dilate_kernel_size), np.uint8
        )
        mask = cv2.dilate(mask, kernel, iterations=dilate_iterations)

        return mask

    def remove_text(
        self,
        image: np.ndarray,
        confidence_threshold: float = 0.2,
        dilate_iterations: int = 3,
        dilate_kernel_size: int = 7,
    ) -> tuple[np.ndarray, list[dict]]:
        """Full pipeline: detect text and inpaint over it.

        Returns (cleaned_image, detections).
        """
        detections = self.detect_text(image, confidence_threshold)

        if not detections:
            return image, []

        mask = self.create_mask(
            image.shape, detections, dilate_iterations, dilate_kernel_size
        )

        # LaMa expects PIL images
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        pil_mask = Image.fromarray(mask)

        result = self.lama(pil_image, pil_mask)

        # Convert back to OpenCV BGR
        result_np = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)

        return result_np, detections
