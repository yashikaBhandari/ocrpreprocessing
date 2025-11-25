import cv2
import numpy as np
from PIL import Image
import pytesseract
from deskew import determine_skew
from typing import Dict, Any
from .base import OrientationComponent
import math
import pytesseract
import numpy as _np


def _compute_skew_fallback_cv(binary_image: np.ndarray) -> float:
    """Estimate skew angle (degrees) using OpenCV HoughLinesP as a fallback.

    Returns an angle in degrees suitable for passing to cv2.getRotationMatrix2D.
    Positive values rotate the image counter-clockwise.
    """
    try:
        h, w = binary_image.shape[:2]

        # Ensure binary_image is single channel and inverted so text is white on black
        img = binary_image.copy()
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # If background is white (mean > 127), invert so text is white
        if img.mean() > 127:
            img = cv2.bitwise_not(img)

        # Morphological approach: connect characters into text lines using a wide, short kernel
        kernel_width = max(15, w // 40)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3))
        dilated = cv2.dilate(img, kernel, iterations=1)
        closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel)

        # Find contours which should correspond to text lines
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Heuristic: choose one or two wide contours near the vertical center of the page
        center_y = h / 2.0
        center_band = (int(h * 0.30), int(h * 0.70))  # 40% central band
        candidate_lines = []
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < (w * h) * 0.0005:  # ignore tiny contours
                continue
            rect = cv2.minAreaRect(cnt)
            (rw, rh) = rect[1]
            ang = rect[-1]
            # Normalize angle reported by minAreaRect to represent the long side orientation
            if rw < rh:
                ang = ang + 90.0
            # Only consider contours that are much wider than tall (likely text lines)
            ratio = (max(rw, rh) / (min(rw, rh) + 1e-6))
            if ratio < 3.0:
                continue
            # centroid Y
            M = cv2.moments(cnt)
            if M.get('m00', 0) == 0:
                continue
            cy = M['m01'] / M['m00']
            candidate_lines.append((cnt, ang, rw, cy, area))

        # Prefer lines near the vertical center and sort by width (rw)
        center_candidates = [c for c in candidate_lines if center_band[0] <= c[3] <= center_band[1]]
        lines_to_use = center_candidates if center_candidates else candidate_lines
        if lines_to_use:
            # choose up to two widest lines
            lines_to_use.sort(key=lambda t: t[2], reverse=True)
            top = lines_to_use[:2]
            angles = [t[1] for t in top]
            med = float(np.median(angles))
            # Return negative so rotation by this angle deskews lines
            return -med

        # If morphological method didn't find reliable lines, fallback to Hough on edges
        edges = cv2.Canny(img, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180.0, threshold=80, minLineLength= max(30, w//20), maxLineGap=10)
        if lines is None or len(lines) == 0:
            return 0.0

        angles = []
        for l in lines:
            x1, y1, x2, y2 = l[0]
            ang = math.degrees(math.atan2((y2 - y1), (x2 - x1)))
            if ang > 90:
                ang -= 180
            if ang < -90:
                ang += 180
            angles.append(ang)

        if not angles:
            return 0.0

        med = float(np.median(angles))
        return -med
    except Exception:
        return 0.0


class OrientationFixer(OrientationComponent):
    def __init__(self, component: OrientationComponent):
        self._component = component

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        image = self._component.apply(image, params)

        try:
            # Convert to grayscale for better OSD detection
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image.copy()
            
            # Enhanced preprocessing for better OSD accuracy
            # 1. Resize if too small (OSD works better on larger images)
            h, w = gray.shape
            if min(h, w) < 300:
                scale = 300 / min(h, w)
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            
            # 2. Denoise heavily
            denoised = cv2.fastNlMeansDenoising(gray, h=15)
            
            # 3. Enhance contrast
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(denoised)
            
            # 4. Adaptive threshold to make text very clear
            binary = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 21, 10
            )
            
            # Try OSD with the preprocessed image
            try:
                osd = pytesseract.image_to_osd(binary, output_type=pytesseract.Output.DICT)
                rotate_angle = osd.get('rotate', 0)
                confidence = osd.get('orientation_conf', 0.0)
                script = osd.get('script', None) or osd.get('script_name', 'Unknown')
                script_conf = osd.get('script_conf', 0.0)
                
                # Boost confidence if script is detected reliably
                if script and script != 'Unknown' and script_conf > 5.0:
                    print(f"✓ Script: {script} (confidence={script_conf:.1f})")
                    if confidence < 1.0:
                        confidence = max(confidence, 1.5)
                        print(f"  Boosted orientation confidence to {confidence:.1f}")
                
                print(f"OSD: Rotate={rotate_angle}°, Confidence={confidence:.1f}, Script={script} ({script_conf:.1f})")
                
                # For very low confidence (<1.0), OSD may be unreliable
                if confidence < 1.0 and rotate_angle != 0:
                    print(f"⚠️ Low OSD confidence ({confidence:.1f}) on noisy image - skipping rotation to avoid errors")
                    print(f"   OSD suggested {rotate_angle}° but confidence too low to trust")
                    return image

                # If rotation suggested, verify between candidate rotations to avoid 90 vs 270 confusion.
                if rotate_angle != 0 and confidence >= 1.0:
                    # Build candidate set: OSD angle and its complement (360 - angle) -> e.g., 270 vs 90
                    candidates = [int(rotate_angle) % 360]
                    complement = (360 - candidates[0]) % 360
                    if complement not in candidates:
                        candidates.append(complement)

                    def _rot_by(deg: int, img: np.ndarray):
                        if deg == 0:
                            return img
                        if deg == 90:
                            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                        if deg == 180:
                            return cv2.rotate(img, cv2.ROTATE_180)
                        if deg == 270:
                            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        # For non-90 multiples, use affine
                        h, w = img.shape[:2]
                        M = cv2.getRotationMatrix2D((w // 2, h // 2), deg, 1.0)
                        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                    def _quick_ocr_score(img_arr: np.ndarray):
                        try:
                            data = pytesseract.image_to_data(img_arr, output_type=pytesseract.Output.DICT, config='--psm 6')
                            texts = [t for t in data.get('text', []) if t and t.strip()]
                            confs = []
                            for c in data.get('conf', []):
                                try:
                                    cv = float(c)
                                except Exception:
                                    continue
                                if cv >= 0:
                                    confs.append(cv)
                            mean_conf = float(np.mean(confs)) if confs else None
                            return len(texts), mean_conf
                        except Exception:
                            return 0, None

                    best = None
                    best_score = (-1, -1.0)  # (words, mean_conf)
                    print(f"OSD candidates to test: {candidates}")
                    for cand in candidates:
                        test_img = _rot_by(cand, image)
                        wcount, mconf = _quick_ocr_score(test_img)
                        print(f"  candidate {cand}° -> words={wcount}, conf={mconf}")
                        score = (wcount, mconf or -1.0)
                        if score[0] > best_score[0] or (score[0] == best_score[0] and score[1] > best_score[1]):
                            best_score = score
                            best = cand

                    if best is None:
                        print(f"No valid rotation candidate found for OSD {rotate_angle}°; skipping")
                        return image

                    print(f"✓ Applying rotation {best}° (chosen among candidates, OSD={rotate_angle}°, confidence={confidence:.1f})")
                    return _rot_by(best, image)
                        
            except Exception as e:
                print(f"Tesseract OSD failed: {e}")

        except Exception as e:
            print(f"Orientation detection failed: {e}")

        return image


class DeskewProcessor(OrientationComponent):
    def __init__(self, component: OrientationComponent):
        self._component = component

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        image = self._component.apply(image, params)

        max_skew = params.get("max_skew", 30.0)  # Allow up to 30° for phone-captured documents
        min_skew = params.get("min_skew", 3.0)   # Don't bother with angles < 3°

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = cv2.bitwise_not(binary)

        try:
            angle = determine_skew(binary)
        except Exception as e:
            print(f"determine_skew raised {e!r}; using OpenCV fallback")
            angle = _compute_skew_fallback_cv(binary)

        # If deskew's skew detection failed or returned suspicious values, fallback to OpenCV estimate
        if angle is None or not isinstance(angle, (int, float)) or math.isnan(angle):
            print("determine_skew returned invalid result; using OpenCV fallback")
            angle = _compute_skew_fallback_cv(binary)

        # Normalize angle into (-90, 90] range first, then map to (-45,45) if it's still large.
        def _normalize_angle(a: float) -> float:
            # wrap into (-90, 90]
            while a <= -90.0:
                a += 180.0
            while a > 90.0:
                a -= 180.0
            # if still large (>45), rotate by ±90 to bring into (-45,45)
            if abs(a) > 45.0:
                if a > 0:
                    a -= 90.0
                else:
                    a += 90.0
            return a

        norm_angle = _normalize_angle(angle)
        if abs(norm_angle - angle) > 1e-6:
            print(f"Normalized large angle {angle:.2f}° -> {norm_angle:.2f}°")
        angle = norm_angle

        # Reject near 45° or 90° angles as false positives (likely borders/lines)
        if abs(abs(angle) - 45) < 10 or abs(abs(angle) - 90) < 10:
            print(f"Skew angle {angle:.2f}° rejected - near 45°/90° (likely false detection)")
            # try fallback estimate once more
            fallback = _compute_skew_fallback_cv(binary)
            if abs(fallback) < 1e-3 or abs(abs(fallback) - 45) < 10:
                return image
            print(f"Using fallback angle {fallback:.2f}°")
            angle = fallback
        
        # Accept 15-30° angles (common for phone-captured documents)
        # This uses text-aware detection from deskew library
        if abs(angle) > max_skew:
            print(f"Skew angle {angle:.2f}° rejected - exceeds max {max_skew}°")
            return image
        
        # Skip very small angles
        if abs(angle) < min_skew:
            print(f"Skew angle {angle:.2f}° too small - skipping")
            return image

        print(f"Applying deskew: {angle:.2f}°")
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        corrected = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Optional verification: run quick OCR before/after and accept deskew only if it improves
        verify = params.get("verify_improvement", True)
        min_conf_gain = params.get("min_conf_gain", 1.5)
        min_word_gain = params.get("min_word_gain", 1)

        if verify:
            def _quick_ocr_stats(img_arr: np.ndarray):
                try:
                    # Use faster psm for line-based documents; convert to RGB for pytesseract
                    pil_img = cv2.cvtColor(img_arr, cv2.COLOR_BGR2RGB) if len(img_arr.shape) == 3 else img_arr
                    data = pytesseract.image_to_data(pil_img, output_type=pytesseract.Output.DICT, config='--psm 6')
                    texts = [t for t in data.get('text', []) if t and t.strip()]
                    confs = []
                    for c in data.get('conf', []):
                        try:
                            cv = float(c)
                        except Exception:
                            continue
                        if cv >= 0:
                            confs.append(cv)
                    mean_conf = float(_np.mean(confs)) if confs else None
                    return len(texts), mean_conf
                except Exception:
                    return 0, None

            before_words, before_conf = _quick_ocr_stats(image)
            after_words, after_conf = _quick_ocr_stats(corrected)
            print(f"Deskew verify: before words={before_words}, conf={before_conf}; after words={after_words}, conf={after_conf}")

            conf_gain = None
            if before_conf is not None and after_conf is not None:
                conf_gain = after_conf - before_conf

            words_gain = after_words - before_words

            accept = False
            if conf_gain is not None and conf_gain >= min_conf_gain:
                accept = True
            if words_gain >= min_word_gain:
                accept = True

            if not accept:
                print("Deskew rejected by verification (no sufficient OCR improvement). Reverting.")
                return image

        return corrected
