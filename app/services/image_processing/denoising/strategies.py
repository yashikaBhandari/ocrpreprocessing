import cv2
import numpy as np
from typing import Dict, Any
from .base import DenoiseStrategy
from .validators import (
    validate_kernel_size,
    validate_positive_int,
    validate_positive_number_as_int
)

class GaussianDenoise(DenoiseStrategy):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        k = validate_kernel_size(params.get("kernel_size", 5))
        return cv2.GaussianBlur(image, (k, k), 0)


class MedianDenoise(DenoiseStrategy):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        k = validate_kernel_size(params.get("kernel_size", 5))
        return cv2.medianBlur(image, k)


class BilateralDenoise(DenoiseStrategy):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        d = validate_positive_int(params.get("kernel_size", 5), "Kernel size")
        sigma_color = validate_positive_int(params.get("sigma_color", 75), "Sigma color")
        sigma_space = validate_positive_int(params.get("sigma_space", 75), "Sigma space")
        return cv2.bilateralFilter(image, d, sigmaColor=sigma_color, sigmaSpace=sigma_space)

class NLMeansDenoise(DenoiseStrategy):
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        h = validate_positive_number_as_int(params.get("h", 10.0), "Strength (h)")
        template = validate_positive_number_as_int(params.get("template_window_size", 7), "Template window size")
        search = validate_positive_number_as_int(params.get("search_window_size", 21), "Search window size")
        return cv2.fastNlMeansDenoising(image, None, h, template, search)


class AdaptiveDenoise(DenoiseStrategy):
    """
    Intelligent denoising that analyzes image and applies appropriate method
    Similar to the intelligent pipeline's enhancement stage
    """
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Calculate Laplacian variance (blur/noise metric)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        print(f"Adaptive denoise: Laplacian variance = {laplacian_var:.2f}")
        
        # If very noisy (low variance), apply strong denoising
        if laplacian_var < 30:
            print("High noise detected - applying fastNlMeansDenoising")
            h = validate_positive_number_as_int(params.get("h", 15.0), "Strength (h)")
            if len(image.shape) == 3:
                return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 21)
            else:
                return cv2.fastNlMeansDenoising(image, None, h, 7, 21)
        
        # If moderately noisy (30-100), apply bilateral filter
        elif laplacian_var < 100:
            print("Moderate noise detected - applying bilateral filter")
            d = validate_positive_int(params.get("kernel_size", 5), "Kernel size")
            return cv2.bilateralFilter(image, d, sigmaColor=75, sigmaSpace=75)
        
        # If clean image (>100), skip or apply very light denoise
        else:
            print("Clean image - skipping aggressive denoising")
            # Light Gaussian blur to reduce minor artifacts
            return cv2.GaussianBlur(image, (3, 3), 0)

