"""
INTELLIGENT CONNECTED OCR PREPROCESSING PIPELINE
=================================================
Each stage processes the OUTPUT of the previous stage
Auto-detects thresholds and only applies when truly needed
Uses best modules from all available resources
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import pytesseract
import base64
from app.services.image_processing.watermark.watermark_remover import WatermarkRemover
from app.core.settings import settings
from app.services.image_processing.orientation import auto_orientation
from app.services.image_processing.denoising.intelligent_denoise import (
    compute_comprehensive_metrics,
    generate_adaptive_configs,
    process_with_config,
    print_metrics
)

logger = logging.getLogger(__name__)


class IntelligentPipeline:
    """
    Smart preprocessing pipeline with connected stages and auto-detection
    
    Pipeline flow (CONNECTED):
    Input → Border Detection → Deskew → Orientation → Enhancement → Binarization → Output
            ↓ (if borders found)   ↓ (if skewed)  ↓ (if rotated) ↓ (if needed)  
         Auto-detect           Text-aware      Auto-detect    CLAHE/Denoise
    """
    
    def __init__(self):
        """Initialize with smart defaults"""
        self.processing_log = []
        self.stage_images = {}  # Store images at each stage for comparison
        # Watermark removal with conservative detection to avoid false positives
        self.watermark_remover = WatermarkRemover(min_watermark_ratio=0.15)  # Higher threshold to reduce false positives
        self.watermark_remover.enabled = True  # Enabled with conservative settings
        
    def process(self, image: np.ndarray, config: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Process image through intelligent connected pipeline
        
        Args:
            image: Input image (output from previous file processing)
            config: Optional configuration overrides
            
        Returns:
            Tuple of (processed_image, detailed_report)
        """
        config = config or {}
        self.processing_log = []
        self.stage_images = {}
        current_image = image.copy()
        
        # Store original image with quality metrics
        self.stage_images['original'] = {
            'image': self._encode_image(image),
            'metrics': self._calculate_quality_metrics(image)
        }
        
        # Calculate OCR accuracy on original image for comparison
        logger.info("Calculating baseline OCR accuracy on original image...")
        original_ocr_metrics = self._calculate_ocr_accuracy(image)
        
        report = {
            'input_shape': image.shape,
            'stages': {},
            'decisions': [],
            'stage_images': {},
            'quality_comparison': {},
            'ocr_comparison': {},
            'total_applied': 0
        }
        
        # ============ STAGE 1: WATERMARK REMOVAL ============
        logger.info("Stage 1: Analyzing watermarks...")
        current_image, watermark_info = self._remove_watermark(current_image)
        report['stages']['watermark_removal'] = watermark_info
        
        if watermark_info['applied']:
            report['total_applied'] += 1
            self.processing_log.append(f"✓ Removed watermark: score={watermark_info.get('watermark_score', 0):.2f}")
            report['decisions'].append({
                'stage': 'watermark_removal',
                'decision': 'APPLY',
                'reason': f"Watermark detected with score {watermark_info.get('watermark_score', 0):.2f}"
            })
        else:
            self.processing_log.append(f"○ Skipped watermark removal: {watermark_info.get('reason', 'No watermark detected')}")
            report['decisions'].append({
                'stage': 'watermark_removal',
                'decision': 'SKIP',
                'reason': watermark_info.get('reason', 'No watermark detected')
            })
        
        # ============ STAGE 2: INTELLIGENT BORDER REMOVAL ============
        logger.info("Stage 2: Analyzing borders...")
        current_image, border_info = self._detect_and_remove_borders(current_image)
        report['stages']['border_removal'] = border_info
        
        if border_info['applied']:
            report['total_applied'] += 1
            self.processing_log.append(f"✓ Removed borders: {border_info['removed_percent']:.1f}% of image")
            report['decisions'].append({
                'stage': 'border_removal',
                'decision': 'APPLY',
                'reason': f"Auto-threshold detected borders (threshold={border_info['threshold_used']})"
            })
        else:
            self.processing_log.append(f"○ Skipped border removal: {border_info.get('reason', 'N/A')}")
            report['decisions'].append({
                'stage': 'border_removal',
                'decision': 'SKIP',
                'reason': border_info.get('reason', 'No borders detected')
            })

        # ============ STAGE 2B: BLACK REGION MASKING (INNER BOXES) ============
        logger.info("Stage 2B: Masking inner black rectangles/boxes...")
        def mask_black_regions(img, min_box_area=400, dark_thresh=40):
            # Convert to grayscale if needed
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
            # Threshold for dark regions
            _, mask = cv2.threshold(gray, dark_thresh, 255, cv2.THRESH_BINARY_INV)
            # Find contours of dark regions
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask_applied = 0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                x, y, w, h = cv2.boundingRect(cnt)
                # Only fill large, solid rectangles (not thin lines or text)
                if area > min_box_area and w > 10 and h > 10:
                    cv2.drawContours(img, [cnt], -1, (255,255,255) if len(img.shape)==3 else 255, thickness=cv2.FILLED)
                    mask_applied += 1
            return img, mask_applied, len(contours)

        current_image, n_masked, n_found = mask_black_regions(current_image)
        report['stages']['black_region_masking'] = {
            'applied': n_masked > 0,
            'regions_masked': n_masked,
            'regions_found': n_found,
            'min_box_area': 400,
            'dark_threshold': 40
        }
        if n_masked > 0:
            report['total_applied'] += 1
            self.processing_log.append(f"✓ Masked {n_masked} black region(s) inside document")
            report['decisions'].append({
                'stage': 'black_region_masking',
                'decision': 'APPLY',
                'reason': f"Masked {n_masked} black region(s) (area>400, threshold=40)"
            })
        else:
            self.processing_log.append(f"○ No large black regions to mask (found={n_found})")
            report['decisions'].append({
                'stage': 'black_region_masking',
                'decision': 'SKIP',
                'reason': f"No large black regions found (area>400, threshold=40)"
            })
        
        # ============ STAGE 3: TEXT-AWARE DESKEW ============
        logger.info("Stage 3: Analyzing skew (text-aware)...")
        current_image, deskew_info = self._intelligent_deskew(current_image)
        report['stages']['deskew'] = deskew_info
        
        if deskew_info['applied']:
            report['total_applied'] += 1
            self.processing_log.append(f"✓ Deskewed: {deskew_info['angle']:.2f}° (method: {deskew_info['method']})")
            report['decisions'].append({
                'stage': 'deskew',
                'decision': 'APPLY',
                'reason': f"Text-aware detection found {deskew_info['angle']:.2f}° skew"
            })
        else:
            self.processing_log.append(f"○ Skipped deskew: {deskew_info.get('reason', 'N/A')}")
            report['decisions'].append({
                'stage': 'deskew',
                'decision': 'SKIP',
                'reason': deskew_info.get('reason', 'No significant skew')
            })
        
        # ============ STAGE 4: ORIENTATION CORRECTION ============
        logger.info("Stage 4: Checking orientation...")
        current_image, orientation_info = self._detect_orientation(current_image)
        
        report['stages']['orientation'] = orientation_info
        if orientation_info['applied']:
            report['total_applied'] += 1
            rotate_angle = orientation_info.get('rotate_angle', 0)
            self.processing_log.append(f"✓ Rotated: {rotate_angle}°")
            report['decisions'].append({
                'stage': 'orientation',
                'decision': 'APPLY',
                'reason': orientation_info.get('reason', f"Rotated {rotate_angle}°")
            })
        else:
            self.processing_log.append(f"○ Skipped orientation: {orientation_info.get('reason', 'Correctly oriented')}")
            report['decisions'].append({
                'stage': 'orientation',
                'decision': 'SKIP',
                'reason': orientation_info.get('reason', 'Image already correctly oriented')
            })
        
        # ============ STAGE 5: INTELLIGENT ENHANCEMENT ============
        logger.info("Stage 5: Analyzing image quality...")
        current_image, enhancement_info = self._intelligent_enhancement(current_image)
        report['stages']['enhancement'] = enhancement_info
        
        if enhancement_info['applied']:
            report['total_applied'] += 1
            self.processing_log.append(f"✓ Enhanced: {', '.join(enhancement_info['methods'])}")
            report['decisions'].append({
                'stage': 'enhancement',
                'decision': 'APPLY',
                'reason': f"Quality analysis: {enhancement_info['analysis']}"
            })
        else:
            self.processing_log.append(f"○ Skipped enhancement: {enhancement_info.get('reason', 'N/A')}")
            report['decisions'].append({
                'stage': 'enhancement',
                'decision': 'SKIP',
                'reason': enhancement_info.get('reason', 'Good quality')
            })
        
        # ============ STAGE 6: ADAPTIVE BINARIZATION (OPTIONAL) ============
        logger.info("Stage 6: Checking if binarization is needed...")
        # Check image characteristics to decide if binarization helps or hurts
        if len(current_image.shape) == 3:
            gray_check = cv2.cvtColor(current_image, cv2.COLOR_BGR2GRAY)
        else:
            gray_check = current_image
        
        mean_intensity = np.mean(gray_check)
        std_intensity = np.std(gray_check)
        laplacian_var = cv2.Laplacian(gray_check, cv2.CV_64F).var()
        
        # SMART DECISION: Skip binarization for high-quality scans
        # Research shows grayscale images often perform BETTER for OCR than binarized images
        should_skip_binarization = False
        skip_reason = ""
        
        # Skip if image is too dark (already poorly processed)
        if mean_intensity < 80:
            should_skip_binarization = True
            skip_reason = f'Image too dark (mean={mean_intensity:.1f}) - preserving grayscale details for OCR'
        
        # Skip if image is bright with good contrast and sharpness (high-quality scan)
        # INCREASED threshold from sharpness > 5000 to > 3000 to catch more high-quality scans
        # Modern OCR engines (Tesseract 4+) work better on grayscale for clean scans
        elif mean_intensity > 180 and std_intensity > 35 and laplacian_var > 3000:
            should_skip_binarization = True
            skip_reason = f'High-quality scan detected (brightness={mean_intensity:.1f}, contrast={std_intensity:.1f}, sharpness={laplacian_var:.1f}) - grayscale optimal for OCR'
        
        # Skip if already binary-like (very high contrast, low grayscale range)
        elif std_intensity > 80 and (mean_intensity < 50 or mean_intensity > 220):
            should_skip_binarization = True
            skip_reason = f'Already high contrast (std={std_intensity:.1f}) - no binarization needed'
        
        # NEW: Skip for medium-quality scans with reasonable sharpness
        # These benefit from grayscale's preserved details
        elif mean_intensity > 150 and laplacian_var > 1500 and std_intensity > 25:
            should_skip_binarization = True
            skip_reason = f'Good quality detected (sharpness={laplacian_var:.1f}, contrast={std_intensity:.1f}) - grayscale preferred for OCR accuracy'
        
        if should_skip_binarization:
            binarization_info = {
                'applied': False,
                'reason': skip_reason,
                'method': 'none_grayscale_optimal',
                'mean_intensity': float(mean_intensity),
                'std_intensity': float(std_intensity),
                'laplacian_var': float(laplacian_var)
            }
            report['stages']['binarization'] = binarization_info
            self.processing_log.append(f"○ Skipped binarization: {skip_reason}")
            report['decisions'].append({
                'stage': 'binarization',
                'decision': 'SKIP',
                'reason': skip_reason
            })
        else:
            # Apply binarization - helps OCR focus on text vs background for low-quality images
            current_image, binarization_info = self._adaptive_binarization(current_image)
            report['stages']['binarization'] = binarization_info
            if binarization_info['applied']:
                report['total_applied'] += 1
                self.processing_log.append(f"✓ Binarized: {binarization_info['method']}")
                report['decisions'].append({
                    'stage': 'binarization',
                    'decision': 'APPLY',
                    'reason': f'Applied binarization for low-quality image (brightness={mean_intensity:.1f}, contrast={std_intensity:.1f})'
                })
        
        report['output_shape'] = current_image.shape
        report['processing_log'] = self.processing_log
        
        # Calculate OCR accuracy on final processed image
        logger.info("Calculating OCR accuracy on processed image...")
        final_ocr_metrics = self._calculate_ocr_accuracy(current_image)
        
        # Store final result with quality metrics (calculate OCR for final only)
        self.stage_images['final'] = {
            'image': self._encode_image(current_image),
            'metrics': self._calculate_quality_metrics(current_image, skip_ocr=False)
        }
        
        # Add all stage images to report
        report['stage_images'] = self.stage_images
        
        # Calculate overall quality improvement
        original_metrics = self.stage_images['original']['metrics']
        final_metrics = self.stage_images['final']['metrics']
        
        report['quality_comparison'] = {
            'noise_reduction': self._calculate_improvement(original_metrics['noise_level'], final_metrics['noise_level'], lower_is_better=True),
            'sharpness_improvement': self._calculate_improvement(original_metrics['sharpness'], final_metrics['sharpness']),
            'contrast_improvement': self._calculate_improvement(original_metrics['contrast'], final_metrics['contrast']),
            'original_metrics': original_metrics,
            'final_metrics': final_metrics
        }
        
        # Calculate OCR accuracy improvement
        report['ocr_comparison'] = {
            'original': original_ocr_metrics,
            'processed': final_ocr_metrics,
            'confidence_improvement': self._calculate_improvement(
                original_ocr_metrics['mean_confidence'], 
                final_ocr_metrics['mean_confidence']
            ),
            'word_count_improvement': self._calculate_improvement(
                original_ocr_metrics['word_count'], 
                final_ocr_metrics['word_count']
            ),
            'character_improvement': self._calculate_improvement(
                original_ocr_metrics['total_characters'], 
                final_ocr_metrics['total_characters']
            )
        }
        
        # Log OCR comparison for debugging
        logger.info(f"OCR Comparison: Original confidence={original_ocr_metrics['mean_confidence']:.1f}%, "
                   f"Processed confidence={final_ocr_metrics['mean_confidence']:.1f}%, "
                   f"Improvement={report['ocr_comparison']['confidence_improvement']:.1f}%")
        
        # Sanitize entire report to remove any nan/inf values that might cause JSON errors
        report = self._sanitize_dict(report)
        
        return current_image, report
    
    def _sanitize_dict(self, obj):
        """
        Recursively sanitize dictionary/list to remove nan/inf values
        Replaces them with 0.0 to prevent JSON serialization errors
        """
        if isinstance(obj, dict):
            return {k: self._sanitize_dict(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._sanitize_dict(item) for item in obj]
        elif isinstance(obj, float):
            if np.isnan(obj) or np.isinf(obj):
                return 0.0
            return obj
        elif isinstance(obj, (np.floating, np.integer)):
            val = float(obj)
            if np.isnan(val) or np.isinf(val):
                return 0.0
            return val
        else:
            return obj
    
    
    def _remove_watermark(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Intelligently detect and remove watermarks while preserving text
        Uses advanced watermark detection and removal techniques
        """
        try:
            # Use watermark remover
            processed_image, metadata = self.watermark_remover.remove(image)
            
            logger.info(f"Watermark removal: {metadata}")
            
            return processed_image, metadata
            
        except Exception as e:
            logger.error(f"Watermark removal failed: {e}")
            return image, {
                'applied': False,
                'reason': f'Error during watermark removal: {str(e)}',
                'error': str(e)
            }
    
    def _detect_and_remove_borders(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Intelligently detect and remove borders using auto-threshold
        Handles both dark borders (black frames) and light borders
        """
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        height, width = gray.shape
        
        # Analyze edge intensities to detect border type
        edge_samples = []
        edge_samples.extend(gray[0, :].tolist())  # Top
        edge_samples.extend(gray[-1, :].tolist())  # Bottom
        edge_samples.extend(gray[:, 0].tolist())  # Left
        edge_samples.extend(gray[:, -1].tolist())  # Right
        
        avg_edge_intensity = np.mean(edge_samples)
        std_edge_intensity = np.std(edge_samples)
        median_edge = np.median(edge_samples)
        
        # Also check interior (content) intensity
        # Sample center region (avoiding edges)
        h_margin = height // 10
        w_margin = width // 10
        if h_margin > 0 and w_margin > 0 and height > 2*h_margin and width > 2*w_margin:
            interior = gray[h_margin:-h_margin, w_margin:-w_margin]
            avg_interior = np.mean(interior)
        else:
            avg_interior = np.mean(gray)
        
        logger.info(f"Border analysis - Edge avg: {avg_edge_intensity:.1f}, Interior avg: {avg_interior:.1f}, Median edge: {median_edge:.1f}")
        
        # DETECT BORDER TYPE
        # Dark border (black frame): edges are dark, interior is light
        # Light border: edges are light, interior varies
        is_dark_border = avg_edge_intensity < 100 and avg_interior > avg_edge_intensity + 50
        
        if is_dark_border:
            # DARK BORDER DETECTION (like your image with black frame)
            # Use INVERSE threshold - find light content within dark border
            logger.info("Dark border detected - using inverse threshold")
            
            # Use a threshold that separates dark border from light content
            # Typically: dark border < 80, light content > 150
            auto_threshold = int(min(100, avg_edge_intensity + 40))
            
            # Find WHITE content within BLACK border
            _, thresh = cv2.threshold(gray, auto_threshold, 255, cv2.THRESH_BINARY)
            
            # More aggressive morphological operations for dark borders
            # to better separate content from border
            kernel_large = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_large)
            thresh = cv2.dilate(thresh, kernel_large, iterations=2)
            
        else:
            # LIGHT BORDER DETECTION (normal documents)
            # Adaptive based on image brightness
            if avg_edge_intensity > 180:
                # Bright document - conservative
                auto_threshold = int(min(60, avg_edge_intensity - 100))
            else:
                # Darker document - moderate
                auto_threshold = int(min(80, avg_edge_intensity + 2 * std_edge_intensity))
            
            auto_threshold = max(30, auto_threshold)
            _, thresh = cv2.threshold(gray, auto_threshold, 255, cv2.THRESH_BINARY)
            
            # Standard morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return image, {
                'applied': False,
                'reason': 'No contours found',
                'threshold_used': auto_threshold,
                'border_type': 'dark' if is_dark_border else 'light'
            }
        
        logger.info(f"Found {len(contours)} contours")
        
        # Find largest contour (should be the content area for dark borders)
        biggest = None
        max_area = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            # Log significant contours for debugging
            if area > (width * height * 0.05):
                logger.info(f"Contour area: {area:.0f} ({area/(width*height)*100:.1f}% of image)")
            
            if area > max_area:
                # For dark borders, we want the largest white region (content)
                # Minimum 5% of image to avoid noise
                if area > (width * height * 0.05):
                    biggest = contour
                    max_area = area
        
        if biggest is None:
            return image, {
                'applied': False,
                'reason': 'No suitable content region found (all contours < 5% of image)',
                'threshold_used': auto_threshold,
                'border_type': 'dark' if is_dark_border else 'light',
                'contours_found': len(contours)
            }
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(biggest)
        
        logger.info(f"Selected contour bounding box: ({x}, {y}, {w}, {h})")
        
        # Calculate metrics
        original_area = height * width
        cropped_area = w * h
        removed_percent = float(((original_area - cropped_area) / original_area) * 100)
        
        logger.info(f"Border crop candidate - Size: {w}x{h}, Original: {width}x{height}, Remove: {removed_percent:.1f}%")
        
        # SAFETY CHECK 1: Ensure crop is reasonable size
        # For dark borders, we expect to keep most of the image (the light content)
        min_dimension = 100 if not is_dark_border else max(width * 0.3, height * 0.3)
        
        if w < min_dimension or h < min_dimension:
            return image, {
                'applied': False,
                'reason': f'Detected region too small ({w}x{h}, min={min_dimension:.0f}) - likely false detection',
                'threshold_used': int(auto_threshold),
                'removed_percent': removed_percent,
                'detected_size': (int(w), int(h)),
                'border_type': 'dark' if is_dark_border else 'light'
            }
        
        # SAFETY CHECK 2: For dark borders, we should remove LESS than 50% (keeping the content)
        # For light borders, similar logic
        if removed_percent > 60:
            return image, {
                'applied': False,
                'reason': f'Would remove {removed_percent:.1f}% of image (> 60%) - too aggressive',
                'threshold_used': int(auto_threshold),
                'removed_percent': removed_percent,
                'border_type': 'dark' if is_dark_border else 'light'
            }
        
        # SAFETY CHECK 3: Ensure we're actually removing a border (at least 1% for dark borders, 2% for light)
        min_removal = 1.0 if is_dark_border else 2.0
        if removed_percent < min_removal:
            return image, {
                'applied': False,
                'reason': f'Border too small ({removed_percent:.1f}% < {min_removal}%)',
                'threshold_used': int(auto_threshold),
                'removed_percent': removed_percent,
                'border_type': 'dark' if is_dark_border else 'light'
            }
        
        # Crop the image
        if len(image.shape) == 3:
            cropped = image[y:y+h, x:x+w].copy()
        else:
            cropped = image[y:y+h, x:x+w].copy()

        # --- NEW: Mask any remaining black/dark pixels at the borders to pure white ---
        # Define a border width (in pixels) to check for dark regions
        border_width = max(5, min(cropped.shape[0], cropped.shape[1]) // 50)
        mask = np.zeros(cropped.shape[:2], dtype=np.uint8)
        mask[:, :] = 255  # Start with all white

        # Threshold for "black" (very dark)
        dark_thresh = 40
        # Top border
        mask[0:border_width, :][np.mean(cropped[0:border_width, :], axis=-1 if len(cropped.shape)==3 else None) < dark_thresh] = 0
        # Bottom border
        mask[-border_width:, :][np.mean(cropped[-border_width:, :], axis=-1 if len(cropped.shape)==3 else None) < dark_thresh] = 0
        # Left border
        mask[:, 0:border_width][np.mean(cropped[:, 0:border_width], axis=-1 if len(cropped.shape)==3 else None) < dark_thresh] = 0
        # Right border
        mask[:, -border_width:][np.mean(cropped[:, -border_width:], axis=-1 if len(cropped.shape)==3 else None) < dark_thresh] = 0

        # Set all masked (black) pixels to white in the cropped image
        if len(cropped.shape) == 3:
            for c in range(3):
                cropped[:, :, c][mask == 0] = 255
        else:
            cropped[mask == 0] = 255

        return cropped, {
            'applied': True,
            'auto_threshold': True,
            'threshold_used': int(auto_threshold),
            'border_type': 'dark' if is_dark_border else 'light',
            'borders_removed': 4,
            'crop_boundaries': {
                'left': int(x),
                'top': int(y),
                'right': int(x + w),
                'bottom': int(y + h)
            },
            'removed_percent': removed_percent,
            'original_size': (int(width), int(height)),
            'cropped_size': (int(w), int(h)),
            'mask_applied': True,
            'mask_border_width': int(border_width),
            'mask_dark_threshold': int(dark_thresh)
        }
    
    def _intelligent_deskew(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Text-aware deskew using minimum area rectangle
        Only applies if angle exceeds auto-detected threshold
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Detect text regions first
        text_boxes = self._detect_text_regions(gray)
        
        if len(text_boxes) == 0:
            # Fallback to traditional method
            angle = self._calculate_skew_angle(gray)
            method = 'global'
        else:
            # Use text regions for accurate skew detection
            angle = self._calculate_skew_from_text_regions(gray, text_boxes)
            method = 'text_aware'
        
        # Auto-threshold: analyze angle significance
        # Thresholds are configurable via settings (.env):
        #  - settings.deskew_text_threshold for text-aware detection
        #  - settings.deskew_global_threshold for global detection
        auto_threshold = float(settings.deskew_text_threshold) if method == 'text_aware' else float(settings.deskew_global_threshold)
        
        # IMPORTANT: Handle large angles carefully
        # Real document skew can be 15-30° for photos taken at an angle
        # But angles close to 45°, 90° are likely false detections from image borders
        abs_angle = abs(angle)
        
        # Check if this is likely a false detection (close to 45° or 90°)
        is_near_45 = abs(abs_angle - 45) < 10  # Within 10° of 45°
        is_near_90 = abs(abs_angle - 90) < 10  # Within 10° of 90°
        
        # If angle is very large AND near a cardinal angle, reject it
        if abs_angle > 30 and (is_near_45 or is_near_90):
            return image, {
                'applied': False,
                'reason': f'Angle {angle:.2f}° rejected - likely false detection (near {45 if is_near_45 else 90}°)',
                'detected_angle': float(angle),
                'auto_threshold': float(auto_threshold),
                'method': method,
                'text_regions_found': int(len(text_boxes))
            }
        
        # For angles 15-30°, require text-aware method (more reliable)
        if abs_angle > 15 and method == 'global':
            return image, {
                'applied': False,
                'reason': f'Angle {angle:.2f}° requires text-aware detection (only global available)',
                'detected_angle': float(angle),
                'auto_threshold': float(auto_threshold),
                'method': method,
                'text_regions_found': int(len(text_boxes))
            }
        
        if abs(angle) < auto_threshold:
            return image, {
                'applied': False,
                'reason': f'Angle {angle:.2f}° below threshold {auto_threshold}°',
                'detected_angle': float(angle),
                'auto_threshold': float(auto_threshold),
                'method': method,
                'text_regions_found': int(len(text_boxes))
            }
        # OPTIONAL VERIFICATION: perform a quick OCR check to make deskew adaptive
        # If enabled in settings, only apply deskew when OCR metrics (mean_confidence
        # or word_count) improve by configured amounts. This prevents unnecessary
        # rotations for marginal improvements.
        try:
            if getattr(settings, 'deskew_verify_improvement', False):
                logger.info("Deskew verification enabled - running quick OCR check")

                # Resize image to speed up OCR checks (preserve aspect ratio)
                max_dim = 800
                h, w = gray.shape[:2]
                scale = 1.0
                if max(h, w) > max_dim:
                    scale = max_dim / float(max(h, w))

                def _resize_for_check(img):
                    if scale == 1.0:
                        return img.copy()
                    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

                base_for_ocr = _resize_for_check(gray)

                # Get OCR metrics on original (fast)
                orig_metrics = self._calculate_ocr_accuracy(base_for_ocr)

                # Create rotated candidate (small rotation around image center)
                ch, cw = base_for_ocr.shape[:2]
                c_center = (cw // 2, ch // 2)
                rot_m = cv2.getRotationMatrix2D(c_center, angle, 1.0)
                cos = np.abs(rot_m[0, 0])
                sin = np.abs(rot_m[0, 1])
                nW = int((ch * sin) + (cw * cos))
                nH = int((ch * cos) + (cw * sin))
                rot_m[0, 2] += (nW / 2) - c_center[0]
                rot_m[1, 2] += (nH / 2) - c_center[1]
                rotated_for_check = cv2.warpAffine(base_for_ocr, rot_m, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

                rotated_metrics = self._calculate_ocr_accuracy(rotated_for_check)

                conf_gain = rotated_metrics.get('mean_confidence', 0.0) - orig_metrics.get('mean_confidence', 0.0)
                word_gain = rotated_metrics.get('word_count', 0) - orig_metrics.get('word_count', 0)

                logger.info(f"Deskew verification results: conf_gain={conf_gain:.2f}, word_gain={word_gain}")

                min_conf_gain = float(getattr(settings, 'deskew_min_confidence_gain', 2.0))
                min_word_gain = int(getattr(settings, 'deskew_min_word_gain', 2))

                if conf_gain < min_conf_gain and word_gain < min_word_gain:
                    return image, {
                        'applied': False,
                        'reason': f'Deskew rejected by OCR verification (conf_gain={conf_gain:.2f} < {min_conf_gain} and word_gain={word_gain} < {min_word_gain})',
                        'detected_angle': float(angle),
                        'auto_threshold': float(auto_threshold),
                        'method': method,
                        'text_regions_found': int(len(text_boxes)),
                        'ocr_orig_conf': float(orig_metrics.get('mean_confidence', 0.0)),
                        'ocr_rot_conf': float(rotated_metrics.get('mean_confidence', 0.0)),
                        'ocr_orig_words': int(orig_metrics.get('word_count', 0)),
                        'ocr_rot_words': int(rotated_metrics.get('word_count', 0))
                    }
                else:
                    logger.info("Deskew verification passed - will apply rotation")
        except Exception as e:
            logger.warning(f"Deskew verification failed: {e} - proceeding with deskew decision based on thresholds")
        
        # Apply rotation
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Calculate new dimensions to avoid cropping
        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin) + (width * cos))
        new_height = int((height * cos) + (width * sin))
        
        # Adjust rotation matrix
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]
        
        rotated = cv2.warpAffine(
            image, rotation_matrix, (new_width, new_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255) if len(image.shape) == 2 else (255, 255, 255)
        )
        
        return rotated, {
            'applied': True,
            'angle': float(angle),
            'auto_threshold': True,
            'threshold_used': float(auto_threshold),
            'method': method,
            'text_regions_found': int(len(text_boxes)),
            'skew_corrected': True,
            'perspective_corrected': False
        }
    
    def _detect_text_regions(self, gray: np.ndarray) -> List[Tuple]:
        """Detect text regions using contour-based method"""
        # Adaptive threshold
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11, 2
        )
        
        # Morphological operations to connect text
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter by size and aspect ratio
        height, width = gray.shape
        min_area = (width * height) * 0.001
        max_area = (width * height) * 0.9
        
        text_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                if 0.5 < aspect_ratio < 20:
                    text_boxes.append((x, y, w, h))
        
        return text_boxes
    
    def _calculate_skew_angle(self, gray: np.ndarray) -> float:
        """Calculate skew angle using minimum area rectangle"""
        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0.0
        
        # Get angles from contours
        angles = []
        for contour in contours:
            if len(contour) >= 5:
                rect = cv2.minAreaRect(contour)
                angle = rect[2]
                
                # Normalize angle
                if angle < -45:
                    angle += 90
                
                angles.append(angle)
        
        if not angles:
            return 0.0
        
        # Use median angle for robustness
        return np.median(angles)
    
    def _calculate_skew_from_text_regions(self, gray: np.ndarray, text_boxes: List[Tuple]) -> float:
        """Calculate skew from text region angles"""
        angles = []
        
        for (x, y, w, h) in text_boxes:
            roi = gray[y:y+h, x:x+w]
            edges = cv2.Canny(roi, 50, 150)
            
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=w//2, maxLineGap=10)
            
            if lines is not None:
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                    
                    # Normalize to -45 to 45
                    if angle < -45:
                        angle += 90
                    elif angle > 45:
                        angle -= 90
                    
                    angles.append(angle)
        
        if not angles:
            return self._calculate_skew_angle(gray)
        
        return np.median(angles)
    
    def _detect_orientation(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        SMART orientation detection for rotated documents
        First checks if image is already correctly oriented (horizontal text)
        Only rotates if text is genuinely sideways/upside-down
        Tests all 4 orientations (0°, 90°, 180°, 270°) only if needed
        Uses multiple methods: OSD + OCR confidence testing
        """
        # Delegate to the new auto_orientation module which performs
        # brute-force OSD + center-crop verification across 0/90/180/270.
        try:
            needed = auto_orientation.get_orientation(image)
            logger.debug(f"auto_orientation decided needed rotation: {needed}°")

            if needed == 0:
                return image, {
                    'applied': False,
                    'reason': 'auto_orientation: already correct (0°)',
                    'rotate_angle': 0,
                    'confidence': 1.0,
                    'method': 'auto_orientation'
                }

            # auto_orientation.auto_fix_orientation rotates by -angle internally
            corrected = auto_orientation.auto_fix_orientation(image)

            # Additional verification: when choosing between 90° and 270°, prefer
            # the orientation that yields better quick-OCR metrics (word count then mean conf).
            try:
                if int(needed) in (90, 270):
                    def _quick_ocr_stats(img_arr):
                        try:
                            if len(img_arr.shape) == 3:
                                tgray = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY)
                            else:
                                tgray = img_arr.copy()
                            # small resize to speed up
                            h0, w0 = tgray.shape[:2]
                            if min(h0, w0) > 1000:
                                scale = 1000.0 / float(min(h0, w0))
                                tgray = cv2.resize(tgray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                            tden = cv2.fastNlMeansDenoising(tgray, None, h=10)
                            tclahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
                            tenh = tclahe.apply(tden)
                            tbin = cv2.adaptiveThreshold(tenh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3)
                            data = pytesseract.image_to_data(tbin, output_type=pytesseract.Output.DICT, config='--psm 6')
                            words = [w for w, c in zip(data.get('text', []), data.get('conf', [])) if w.strip() and str(c) != '-1' and float(c) > 40]
                            confs = [float(c) for c in data.get('conf', []) if str(c) != '-1' and float(c) > 0]
                            meanc = float(np.mean(confs)) if confs else 0.0
                            return len(words), meanc
                        except Exception:
                            return 0, 0.0

                    cand90 = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                    cand270 = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    w90, c90 = _quick_ocr_stats(cand90)
                    w270, c270 = _quick_ocr_stats(cand270)
                    logger.debug(f"auto_orientation verification: 90° -> words={w90}, conf={c90}; 270° -> words={w270}, conf={c270}")
                    # prefer higher word count, then mean conf
                    if w90 > w270 or (w90 == w270 and c90 >= c270):
                        # choose 90°
                        selected_angle = 90
                        final_img = cand90
                        selected_words, selected_conf = w90, c90
                    else:
                        selected_angle = 270
                        final_img = cand270
                        selected_words, selected_conf = w270, c270

                    # If selected angle differs from auto_orientation choice, use it
                    if selected_angle != int(needed):
                        logger.info(f"auto_orientation verification switched from {int(needed)}° to {selected_angle}° based on quick OCR stats")
                        return final_img, {
                            'applied': True,
                            'reason': f'Rotated {selected_angle}° using auto_orientation_verified',
                            'rotate_angle': int(selected_angle),
                            'confidence': float(selected_conf),
                            'method': 'auto_orientation_verified'
                        }
            except Exception as e:
                logger.debug(f"auto_orientation verification failed: {e}")

            return corrected, {
                'applied': True,
                'reason': f'Rotated {int(needed)}° using auto_orientation',
                'rotate_angle': int(needed),
                'confidence': 1.0,
                'method': 'auto_orientation'
            }
        except Exception as e:
            logger.error(f"auto_orientation integration failed: {e}")
            return image, {
                'applied': False,
                'reason': f'auto_orientation failed: {e}',
                'rotate_angle': 0,
                'confidence': 0.0,
                'method': 'error'
            }
    
    def _detect_orientation_by_aspect_ratio(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Fallback: Detect orientation based on aspect ratio
        Documents/receipts are usually portrait (taller than wide)
        BUT: Only rotate if SIGNIFICANTLY landscape (very wide)
        """
        h, w = image.shape[:2]
        aspect_ratio = w / h
        
        logger.info(f"Aspect ratio detection: {w}x{h} = {aspect_ratio:.2f}")
        
        # Only rotate if image is VERY landscape (much wider than tall)
        # Changed from 1.3 to 1.8 to avoid false rotations
        # Receipts in landscape are usually 2:1 or wider
        if aspect_ratio > 1.8:  # At least 80% wider than tall
            # Rotate 90° CLOCKWISE to make it portrait
            rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            return rotated, {
                'applied': True,
                'reason': f'Aspect ratio {aspect_ratio:.2f} > 1.8 (very landscape), rotated 90° clockwise',
                'rotate_angle': int(90),
                'confidence': float(0.0),
                'method': 'aspect_ratio_heuristic'
            }
        
        # If aspect ratio is reasonable (< 1.8), assume correct
        # This covers portrait, square, and slightly landscape images
        return image, {
            'applied': False,
            'reason': f'Aspect ratio {aspect_ratio:.2f} <= 1.8, orientation appears correct',
            'rotate_angle': int(0),
            'confidence': float(0.0),
            'method': 'aspect_ratio_heuristic'
        }
    
    def _intelligent_enhancement(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Advanced intelligent denoising and enhancement using your custom module
        Analyzes image characteristics and adaptively applies the most suitable techniques
        """
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        try:
            # Use your comprehensive metrics analysis
            logger.info("Running intelligent denoise analysis...")
            metrics = compute_comprehensive_metrics(gray)
            
            # Log metrics
            logger.info(f"Noise level: {metrics.noise_level:.2f}, Type: {metrics.noise_type.value}")
            logger.info(f"SNR: {metrics.snr:.1f}dB, PSNR: {metrics.psnr:.1f}dB")
            logger.info(f"Sharpness: {metrics.laplacian_var:.1f}, Blur: {metrics.blur_amount:.3f}")
            
            # IMPORTANT: Skip denoising for clean, high-quality images
            # Only denoise if image truly needs it
            if metrics.noise_type.value == 'clean' and metrics.noise_level < 5.0 and metrics.snr > 20.0:
                logger.info("Image is already clean - skipping denoising")
                return image, {
                    'applied': False,
                    'reason': f'Image already clean (noise_level={metrics.noise_level:.2f}, SNR={metrics.snr:.1f}dB)',
                    'noise_level': float(metrics.noise_level),
                    'noise_type': metrics.noise_type.value,
                    'snr': float(metrics.snr),
                    'mean_intensity': float(metrics.mean),
                    'std_intensity': float(metrics.std)
                }
            
            # Generate adaptive configurations based on analysis
            configs = generate_adaptive_configs(metrics)
            logger.info(f"Generated {len(configs)} adaptive strategies")
            
            # Test all configurations and pick the best
            best_enhanced = None
            best_binary = None
            best_score = -1e9
            best_config_name = "none"
            
            for cfg in configs:
                try:
                    enhanced, binary, score = process_with_config(gray, cfg, metrics)
                    logger.info(f"Config '{cfg.name}': score={score:.2f}")
                    
                    if score > best_score:
                        best_score = score
                        best_enhanced = enhanced
                        best_binary = binary
                        best_config_name = cfg.name
                except Exception as e:
                    logger.warning(f"Config '{cfg.name}' failed: {e}")
                    continue
            
            if best_enhanced is not None:
                # Convert back to BGR if original was color
                if len(image.shape) == 3:
                    enhanced = cv2.cvtColor(best_enhanced, cv2.COLOR_GRAY2BGR)
                else:
                    enhanced = best_enhanced
                
                return enhanced, {
                    'applied': True,
                    'methods': [best_config_name],
                    'analysis': f'Intelligent denoise: {metrics.noise_type.value} noise detected',
                    'best_config': best_config_name,
                    'quality_score': float(best_score),
                    'noise_level': float(metrics.noise_level),
                    'snr': float(metrics.snr),
                    'psnr': float(metrics.psnr),
                    'mean_intensity': float(metrics.mean),
                    'std_intensity': float(metrics.std),
                    'laplacian_var': float(metrics.laplacian_var)
                }
            
        except Exception as e:
            logger.error(f"Intelligent denoise failed: {e}, falling back to simple enhancement")
        
        # Fallback to simple enhancement if intelligent denoise fails
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        enhanced = image.copy()
        methods_applied = []
        
        # Simple CLAHE for low contrast
        if std_intensity < 40:
            if len(enhanced.shape) == 3:
                lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                lab = cv2.merge([l, a, b])
                enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(enhanced)
            methods_applied.append('CLAHE (fallback)')
        
        # If no enhancement was needed
        if not methods_applied:
            return image, {
                'applied': False,
                'reason': f'Good image quality - mean={mean_intensity:.1f}, std={std_intensity:.1f}, sharpness={laplacian_var:.1f}',
                'mean_intensity': float(mean_intensity),
                'std_intensity': float(std_intensity),
                'laplacian_var': float(laplacian_var)
            }
        
        return enhanced, {
            'applied': True,
            'methods': methods_applied,
            'analysis': 'Fallback enhancement applied',
            'mean_intensity': float(mean_intensity),
            'std_intensity': float(std_intensity),
            'laplacian_var': float(laplacian_var)
        }
    
    def _adaptive_binarization(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Apply SMART adaptive binarization with minimal noise reduction
        Uses adaptive thresholding with preprocessing to reduce grain
        Detects document type and adjusts parameters accordingly
        
        IMPORTANT: This should only be called for truly low-quality images
        High-quality scans should remain grayscale for best OCR results
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Check image characteristics
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        # MINIMAL preprocessing - removed Gaussian blur that was reducing quality
        # Only apply if image is very noisy
        if std_intensity < 20:  # Very low contrast, slight noise reduction helps
            denoised = cv2.GaussianBlur(gray, (1, 1), 0)  # Minimal blur
        else:
            denoised = gray  # No preprocessing for decent contrast
        
        # Adjust parameters based on image type
        if mean_intensity > 200 and std_intensity > 30:
            # Bright scanned document with good contrast - use gentler parameters
            # Larger block size and higher C for cleaner results
            binary = cv2.adaptiveThreshold(
                denoised, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                25,  # Increased from 21 - larger block = smoother result
                8    # Increased from 6 - higher C = preserve more detail
            )
            method_desc = 'Adaptive (optimized for bright documents)'
            block_size = 25
            constant = 8
        else:
            # Standard adaptive thresholding for other images
            binary = cv2.adaptiveThreshold(
                denoised, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                19,  # Increased from 15 - larger = less grain
                6    # Increased from 4 - higher = less aggressive
            )
            method_desc = 'Adaptive Gaussian with minimal preprocessing'
            block_size = 19
            constant = 6
        
        return binary, {
            'method': method_desc,
            'applied': True,
            'block_size': block_size,
            'constant': constant,
            'threshold_type': 'adaptive',
            'mean_intensity': float(mean_intensity),
            'std_intensity': float(std_intensity)
        }
    
    def _encode_image(self, image: np.ndarray) -> str:
        """
        Convert numpy image to base64 string for web display
        """
        # Convert to RGB if needed
        if len(image.shape) == 3:
            display_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            display_image = image
        
        # Encode as PNG
        _, buffer = cv2.imencode('.png', display_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return f"data:image/png;base64,{img_base64}"
    
    def _calculate_quality_metrics(self, image: np.ndarray, skip_ocr: bool = False) -> Dict:
        """
        Calculate image quality metrics for comparison
        """
        # Convert to grayscale for analysis
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate metrics - convert all numpy types to Python native types
        # Replace nan/inf with 0.0 to avoid JSON serialization errors
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(gray.std())
        brightness = float(gray.mean())
        noise_level = self._estimate_noise(gray)
        
        metrics = {
            'sharpness': 0.0 if np.isnan(sharpness) or np.isinf(sharpness) else sharpness,
            'contrast': 0.0 if np.isnan(contrast) or np.isinf(contrast) else contrast,
            'brightness': 0.0 if np.isnan(brightness) or np.isinf(brightness) else brightness,
            'noise_level': 0.0 if np.isnan(noise_level) or np.isinf(noise_level) else noise_level
        }
        
        return metrics
    
    def _calculate_ocr_accuracy(self, image: np.ndarray) -> Dict:
        """
        Calculate OCR accuracy metrics using Tesseract
        
        Returns:
            Dict with OCR metrics: mean_confidence, word_count, total_characters, text_sample
        """
        try:
            # Convert to grayscale for better OCR
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Preprocess for OCR (simple enhancement)
            # Apply CLAHE for better contrast
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Get OCR data with confidence scores
            ocr_data = pytesseract.image_to_data(
                enhanced, 
                output_type=pytesseract.Output.DICT,
                config='--psm 3'  # Fully automatic page segmentation
            )
            
            # Extract confidence scores (filter out -1 which means no text detected)
            confidences = [
                float(conf) for conf in ocr_data['conf'] 
                if conf != -1 and str(conf).replace('.', '').isdigit()
            ]
            
            # Extract text data
            words = [
                word for word, conf in zip(ocr_data['text'], ocr_data['conf'])
                if word.strip() and conf != -1
            ]
            
            # Get full text for character count and sample
            full_text = pytesseract.image_to_string(enhanced, config='--psm 3')
            
            # Calculate metrics
            mean_confidence = float(np.mean(confidences)) if confidences else 0.0
            word_count = len(words)
            total_characters = len(full_text.strip())
            
            # Get text sample (first 200 chars)
            text_sample = full_text[:200].strip() if full_text else ""
            
            # Handle nan/inf
            if np.isnan(mean_confidence) or np.isinf(mean_confidence):
                mean_confidence = 0.0
            
            return {
                'mean_confidence': round(mean_confidence, 2),
                'word_count': word_count,
                'total_characters': total_characters,
                'text_sample': text_sample,
                'confidence_distribution': {
                    'min': round(float(min(confidences)), 2) if confidences else 0.0,
                    'max': round(float(max(confidences)), 2) if confidences else 0.0,
                    'median': round(float(np.median(confidences)), 2) if confidences else 0.0
                }
            }
            
        except Exception as e:
            logger.error(f"Error calculating OCR accuracy: {str(e)}")
            return {
                'mean_confidence': 0.0,
                'word_count': 0,
                'total_characters': 0,
                'text_sample': '',
                'confidence_distribution': {
                    'min': 0.0,
                    'max': 0.0,
                    'median': 0.0
                },
                'error': str(e)
            }
    

    
    def _estimate_noise(self, gray: np.ndarray) -> float:
        """
        Estimate noise level using median absolute deviation method
        Lower values = less noise
        """
        # Apply median filter
        median = cv2.medianBlur(gray, 5)
        
        # Calculate difference from median (noise)
        diff = np.abs(gray.astype(float) - median.astype(float))
        
        # Median Absolute Deviation (MAD)
        noise_level = np.median(diff)
        
        # Handle nan/inf
        if np.isnan(noise_level) or np.isinf(noise_level):
            return 0.0
        
        return float(noise_level)
    

    def _calculate_improvement(self, original_value: float, final_value: float, lower_is_better: bool = False) -> float:
        """
        Calculate percentage improvement between two values
        
        Args:
            original_value: Original metric value
            final_value: Final metric value after processing
            lower_is_better: If True, lower values are better (e.g., noise)
        
        Returns:
            Percentage improvement (positive = better, negative = worse)
        """
        # Handle nan/inf inputs
        if np.isnan(original_value) or np.isnan(final_value) or np.isinf(original_value) or np.isinf(final_value):
            return 0.0
        
        if original_value == 0:
            return 0.0
        
        if lower_is_better:
            # For metrics where lower is better (like noise)
            improvement = ((original_value - final_value) / original_value) * 100
        else:
            # For metrics where higher is better (like sharpness, contrast)
            improvement = ((final_value - original_value) / original_value) * 100
        
        # Final safety check
        if np.isnan(improvement) or np.isinf(improvement):
            return 0.0
        
        return float(improvement)

