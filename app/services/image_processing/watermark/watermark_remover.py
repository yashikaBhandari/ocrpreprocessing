"""
Watermark Removal Module for OCR Pipeline
Removes semi-transparent watermarks and background patterns while preserving text
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


class WatermarkRemover:
    """Removes watermarks and background patterns from document images."""

    def __init__(self, min_watermark_ratio: float = 0.10):
        """Initialize watermark removal module.
        
        Args:
            min_watermark_ratio: Minimum ratio of low-frequency content to trigger (default: 0.10)
        """
        self.min_watermark_ratio = min_watermark_ratio
        self.enabled = True  # Can be disabled to skip watermark detection entirely

    def detect(self, image: np.ndarray) -> Tuple[bool, Dict[str, Any]]:
        """Detect presence of watermark patterns using multiple methods.
        
        Args:
            image: BGR or grayscale image
            
        Returns:
            (should_process, metadata) tuple
        """
        # If disabled, skip detection
        if not self.enabled:
            return False, {"needs_processing": False, "reason": "watermark_detection_disabled"}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Method 1: Detect faint text patterns (semi-transparent watermarks)
        mid_gray_mask = (gray > 100) & (gray < 220)
        mid_gray_ratio = np.count_nonzero(mid_gray_mask) / (gray.shape[0] * gray.shape[1])

        # Method 2: Morphological background estimation
        kernel_size = max(15, min(gray.shape) // 40)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        background_estimate = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        diff = cv2.absdiff(gray, background_estimate)
        morph_ratio = np.count_nonzero(diff > 10) / (gray.shape[0] * gray.shape[1])

        # Method 3: Edge density analysis
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.count_nonzero(edges) / (gray.shape[0] * gray.shape[1])

        # Method 4: Standard deviation analysis
        std_dev = np.std(gray)
        low_contrast = std_dev < 60

        # Method 5: Repeating pattern detection using FFT
        small = cv2.resize(gray, (200, 200))
        f = np.fft.fft2(small)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        magnitude_sorted = np.sort(magnitude.flatten())
        peak_ratio = magnitude_sorted[-10] / (magnitude_sorted[-100] + 1e-6)
        has_repeating_pattern = peak_ratio > 3.0
        
        # Method 6: Check if this looks like scan noise vs actual watermark
        # Scan noise has random distribution, watermarks have structure
        # Calculate local variance to detect structured patterns
        kernel_size = 15
        mean_local = cv2.blur(gray.astype(float), (kernel_size, kernel_size))
        variance_local = cv2.blur((gray.astype(float) - mean_local) ** 2, (kernel_size, kernel_size))
        variance_std = np.std(variance_local)
        # High variance_std means inconsistent noise (like scan artifacts)
        # Low variance_std means consistent pattern (like watermark)
        is_scan_noise = variance_std > 500  # Random scan noise has high variance

        # Calculate watermark score
        watermark_score = (
            mid_gray_ratio * 0.4 +
            morph_ratio * 0.3 +
            min(edge_density * 10, 1.0) * 0.2 +
            (0.1 if low_contrast else 0.0) +
            (0.15 if has_repeating_pattern else 0.0)
        )

        # EXTREMELY CONSERVATIVE & ADAPTIVE detection
        # Require MULTIPLE STRONG indicators together (AND logic, not OR)
        # This prevents false positives on clean documents with minor artifacts
        should_process = (
            not is_scan_noise and  # Skip if it's scanner noise/grain
            has_repeating_pattern and  # MUST have repeating pattern (watermarks repeat)
            watermark_score > 0.75 and  # High overall score
            morph_ratio > 0.40 and  # Strong morphological evidence
            mid_gray_ratio > 0.45 and  # Significant mid-gray content
            edge_density > 0.20  # Reasonable edge density
        )

        metadata = {
            "watermark_score": float(watermark_score),
            "mid_gray_ratio": float(mid_gray_ratio),
            "morph_ratio": float(morph_ratio),
            "edge_density": float(edge_density),
            "std_dev": float(std_dev),
            "has_repeating_pattern": bool(has_repeating_pattern),
            "peak_ratio": float(peak_ratio),
            "is_scan_noise": bool(is_scan_noise),
            "variance_std": float(variance_std),
            "threshold": self.min_watermark_ratio,
            "needs_processing": should_process
        }

        return should_process, metadata

    def remove(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Remove watermark while preserving text.
        
        Args:
            image: BGR or grayscale image
            
        Returns:
            (processed_image, process_metadata) tuple
        """
        # First detect if watermark exists
        has_watermark, detect_meta = self.detect(image)

        if not has_watermark:
            return image, {
                "applied": False,
                "reason": "no_watermark_detected",
                **detect_meta
            }

        is_color = len(image.shape) == 3
        original = image.copy()

        if is_color:
            # Convert to LAB color space for better separation
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
        else:
            l = image.copy()

        # Remove watermark while preserving text
        result_l = self._remove_watermark_multiscale(l)

        # Convert back to BGR if input was color
        if is_color:
            lab_final = cv2.merge([result_l, a, b])
            result = cv2.cvtColor(lab_final, cv2.COLOR_LAB2BGR)
        else:
            result = result_l

        return result, {
            "applied": True,
            "watermark_score": detect_meta["watermark_score"],
            "method": "conservative_background_removal",
            "text_preserved": True
        }

    def _remove_watermark_multiscale(self, gray: np.ndarray) -> np.ndarray:
        """Remove faint watermarks while preserving text.
        
        Args:
            gray: Grayscale image
            
        Returns:
            Processed grayscale image
        """
        result = gray.copy()

        # Step 1: Identify text areas (dark pixels) - never touch these
        text_mask = gray < 150
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        text_protected = cv2.dilate(text_mask.astype(np.uint8) * 255, kernel, iterations=1)

        # Step 2: Identify watermark areas (light gray, not pure white)
        watermark_candidate_mask = (gray >= 180) & (gray < 245)

        # Step 3: Remove text areas from watermark mask
        watermark_only_mask = watermark_candidate_mask & (text_protected == 0)

        # Step 4: Brighten watermark areas to push them to white
        if np.any(watermark_only_mask):
            watermark_pixels = gray[watermark_only_mask]
            brightening = 255 - watermark_pixels
            result[watermark_only_mask] = np.clip(
                watermark_pixels + (brightening * 0.8).astype(np.uint8),
                0, 255
            )

        # Step 5: Apply denoising to remove repeating patterns (non-text areas only)
        non_text_areas = text_protected == 0
        if np.count_nonzero(non_text_areas) > 1000:
            temp = result.copy()
            denoised = cv2.fastNlMeansDenoising(temp, None, h=10, templateWindowSize=7, searchWindowSize=21)
            result[non_text_areas] = denoised[non_text_areas]

        # Step 6: Ensure text areas remain untouched
        result[text_mask] = gray[text_mask]

        return result


