#!/usr/bin/env python3
"""
intelligent_denoise.py

Advanced intelligent denoising pipeline that analyzes image characteristics
and adaptively applies the most suitable denoising techniques.

Features:
- Multi-metric image analysis (noise type, intensity, texture, degradation)
- Adaptive denoising strategy selection
- Multiple denoising techniques (NLM, Bilateral, Morphological, Frequency domain)
- Iterative refinement with quality scoring
- Texture-preserving noise removal

Usage:
    python intelligent_denoise.py /path/to/input.jpg out_prefix --debug-dir debug_out
"""

import os
import cv2
import numpy as np
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from enum import Enum
from scipy import ndimage
from scipy.fft import fft2, ifft2, fftshift, ifftshift

# Optional libs
try:
    from skimage.filters import threshold_sauvola, threshold_niblack
    from skimage.restoration import denoise_nl_means, estimate_sigma, denoise_tv_chambolle
    from skimage import exposure
    _HAS_SKIMAGE = True
except Exception:
    _HAS_SKIMAGE = False


class NoiseType(Enum):
    """Types of noise detected in image"""
    GAUSSIAN = "gaussian"
    SALT_PEPPER = "salt_pepper"
    SPECKLE = "speckle"
    POISSON = "poisson"
    MIXED = "mixed"
    CLEAN = "clean"


@dataclass
class ImageMetrics:
    """Comprehensive image quality and noise metrics"""
    # Basic statistics
    mean: float
    std: float
    dynamic_range: float
    contrast: float
    
    # Noise metrics
    noise_level: float
    noise_std: float
    snr: float  # Signal-to-noise ratio
    psnr: float  # Peak signal-to-noise ratio
    
    # Noise type indicators
    salt_ratio: float
    pepper_ratio: float
    gaussian_noise: float
    speckle_noise: float
    
    # Texture and edge metrics
    edge_density: float
    edge_strength: float
    laplacian_var: float
    texture_complexity: float
    
    # Degradation indicators
    blur_amount: float
    compression_artifacts: float
    
    # Image properties
    height: int
    width: int
    
    # Derived properties
    noise_type: NoiseType
    is_low_contrast: bool
    is_blurry: bool
    needs_enhancement: bool


@dataclass
class DenoiseConfig:
    """Configuration for denoising pipeline"""
    name: str
    
    # Upscaling
    target_h: int = 1900
    min_scale: float = 2.0
    
    # Multi-stage denoising
    denoise_stages: int = 1
    
    # Non-local means
    use_nlm: bool = True
    nlm_h: float = 10.0
    nlm_template: int = 7
    nlm_search: int = 21
    
    # Bilateral filter
    use_bilateral: bool = True
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0
    
    # Median filter (salt & pepper)
    use_median: bool = False
    median_ksize: int = 3
    median_iterations: int = 1
    
    # Morphological operations
    use_morphology: bool = False
    morph_operation: str = "open"  # "open", "close", or "both"
    morph_kernel_size: int = 2
    
    # Frequency domain filtering
    use_frequency_filter: bool = False
    freq_cutoff_ratio: float = 0.15  # Fraction of image size
    
    # Total variation denoising
    use_tv_denoise: bool = False
    tv_weight: float = 0.1
    
    # Wiener filter
    use_wiener: bool = False
    wiener_noise_var: float = 0.01
    
    # Gaussian smoothing
    use_gaussian: bool = False
    gaussian_ksize: int = 5
    gaussian_sigma: float = 1.0
    
    # Contrast enhancement
    use_clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    
    # Gamma correction
    gamma: float = 1.0
    
    # Adaptive histogram equalization
    use_hist_eq: bool = False
    
    # Sharpening
    sharpen_amount: float = 0.0  # 0 = no sharpening
    sharpen_sigma: float = 1.0
    
    # Thresholding
    threshold_method: str = "sauvola"  # "sauvola", "niblack", "adaptive", "otsu"
    sauvola_window: int = 25
    sauvola_k: float = 0.2
    adaptive_block: int = 25
    adaptive_c: int = 10
    
    # Component filtering
    min_comp_area: int = 20
    min_comp_height: int = 4
    min_comp_width: int = 2


def _ensure_odd(value: int) -> int:
    """Ensure value is odd (required for many CV operations)"""
    return value if value % 2 == 1 else value + 1


def _safe_divide(a: np.ndarray, b: np.ndarray, default: float = 0.0) -> np.ndarray:
    """Safe division avoiding divide by zero"""
    return np.divide(a, b, out=np.full_like(a, default, dtype=np.float32), where=b!=0)


def compute_comprehensive_metrics(gray: np.ndarray) -> ImageMetrics:
    """
    Analyze image and compute comprehensive quality/noise metrics.
    This drives all downstream denoising decisions.
    """
    gray_f = gray.astype(np.float32)
    h, w = gray.shape
    
    # Basic statistics
    mean = float(np.mean(gray_f))
    std = float(np.std(gray_f))
    p5 = float(np.percentile(gray_f, 5))
    p95 = float(np.percentile(gray_f, 95))
    dynamic_range = p95 - p5
    
    # Contrast (RMS contrast)
    contrast = float(np.sqrt(np.mean((gray_f - mean) ** 2)))
    
    # Noise estimation via high-frequency analysis
    blur = cv2.GaussianBlur(gray_f, (5, 5), 1.5)
    noise_map = np.abs(gray_f - blur)
    noise_level = float(np.mean(noise_map))
    noise_std = float(np.std(noise_map))
    
    # Robust sigma estimation
    if _HAS_SKIMAGE:
        try:
            sigma = estimate_sigma(gray_f / 255.0, channel_axis=None)
            noise_std = max(noise_std, float(sigma * 255.0))
        except:
            pass
    
    # Signal-to-noise ratio
    signal_power = float(np.mean(gray_f ** 2))
    noise_power = float(np.mean(noise_map ** 2))
    snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
    psnr = 10 * np.log10((255.0 ** 2) / (noise_power + 1e-10))
    
    # Salt and pepper noise detection
    salt_ratio = float(np.mean(gray >= 250))
    pepper_ratio = float(np.mean(gray <= 5))
    
    # Gaussian noise indicator (histogram roughness)
    hist, _ = np.histogram(gray, bins=50, range=(0, 255))
    hist_smooth = ndimage.gaussian_filter1d(hist.astype(float), sigma=2)
    hist_roughness = float(np.mean(np.abs(hist.astype(float) - hist_smooth)))
    gaussian_noise = hist_roughness / (float(np.max(hist)) + 1.0)
    
    # Speckle noise (multiplicative noise via coefficient of variation)
    local_std = ndimage.generic_filter(gray_f, np.std, size=5)
    local_mean = ndimage.generic_filter(gray_f, np.mean, size=5)
    coef_var = _safe_divide(local_std, local_mean + 1e-10)
    speckle_noise = float(np.mean(coef_var))
    
    # Edge detection
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    edge_density = float(np.mean(edge_magnitude > 30))
    edge_strength = float(np.mean(edge_magnitude))
    
    # Laplacian variance (sharpness measure)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(laplacian.var())
    
    # Texture complexity via gradient statistics
    grad_x = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    texture_complexity = float(np.std(grad_x) + np.std(grad_y))
    
    # Blur detection via frequency domain
    f_transform = fftshift(fft2(gray_f))
    magnitude_spectrum = np.abs(f_transform)
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    
    # High frequency energy (outer region)
    mask_high = ((y - cy)**2 + (x - cx)**2) > (min(h, w) * 0.15)**2
    high_freq_energy = float(np.sum(magnitude_spectrum[mask_high]))
    
    # Low frequency energy (center region)
    mask_low = ((y - cy)**2 + (x - cx)**2) <= (min(h, w) * 0.05)**2
    low_freq_energy = float(np.sum(magnitude_spectrum[mask_low]))
    
    # Blur indicator: ratio
    blur_amount = low_freq_energy / (high_freq_energy + 1e-10)
    blur_amount = min(100.0, blur_amount)
    
    # Compression artifacts (blockiness detection)
    block_size = 8
    block_diff = 0.0
    count = 0
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            if i + block_size < h and j + block_size < w:
                right_edge = gray_f[i:i+block_size, j+block_size-1]
                left_next = gray_f[i:i+block_size, min(j+block_size, w-1)]
                bottom_edge = gray_f[i+block_size-1, j:j+block_size]
                top_next = gray_f[min(i+block_size, h-1), j:j+block_size]
                block_diff += np.mean(np.abs(right_edge - left_next))
                block_diff += np.mean(np.abs(bottom_edge - top_next))
                count += 2
    compression_artifacts = float(block_diff / max(count, 1))
    
    # Determine dominant noise type
    if (salt_ratio + pepper_ratio > 0.01) and gaussian_noise > 0.15:
        noise_type = NoiseType.MIXED
    elif salt_ratio + pepper_ratio > 0.015:
        noise_type = NoiseType.SALT_PEPPER
    elif speckle_noise > 0.3:
        noise_type = NoiseType.SPECKLE
    elif gaussian_noise > 0.2 or noise_level > 8.0:
        noise_type = NoiseType.GAUSSIAN
    else:
        noise_type = NoiseType.CLEAN
    
    # Derived flags
    is_low_contrast = dynamic_range < 80 or contrast < 35
    is_blurry = lap_var < 100 or blur_amount > 2.0
    needs_enhancement = is_low_contrast or is_blurry or noise_level > 10.0
    
    return ImageMetrics(
        mean=mean, std=std, dynamic_range=dynamic_range, contrast=contrast,
        noise_level=noise_level, noise_std=noise_std, snr=snr, psnr=psnr,
        salt_ratio=salt_ratio, pepper_ratio=pepper_ratio,
        gaussian_noise=gaussian_noise, speckle_noise=speckle_noise,
        edge_density=edge_density, edge_strength=edge_strength,
        laplacian_var=lap_var, texture_complexity=texture_complexity,
        blur_amount=blur_amount, compression_artifacts=compression_artifacts,
        height=h, width=w,
        noise_type=noise_type, is_low_contrast=is_low_contrast,
        is_blurry=is_blurry, needs_enhancement=needs_enhancement
    )


def print_metrics(metrics: ImageMetrics, prefix: str = "[i]"):
    """Print comprehensive metrics"""
    print(f"{prefix} Image Metrics:")
    print(f"    Size: {metrics.width}x{metrics.height}")
    print(f"    Mean: {metrics.mean:.1f}, Std: {metrics.std:.1f}, Range: {metrics.dynamic_range:.1f}")
    print(f"    Contrast: {metrics.contrast:.1f}, SNR: {metrics.snr:.1f}dB, PSNR: {metrics.psnr:.1f}dB")
    print(f"    Noise: level={metrics.noise_level:.2f}, std={metrics.noise_std:.2f}, type={metrics.noise_type.value}")
    print(f"    Salt: {metrics.salt_ratio:.3f}, Pepper: {metrics.pepper_ratio:.3f}")
    print(f"    Gaussian: {metrics.gaussian_noise:.3f}, Speckle: {metrics.speckle_noise:.3f}")
    print(f"    Edges: density={metrics.edge_density:.3f}, strength={metrics.edge_strength:.1f}")
    print(f"    Sharpness: lap_var={metrics.laplacian_var:.1f}, blur={metrics.blur_amount:.3f}")
    print(f"    Texture: {metrics.texture_complexity:.1f}")
    print(f"    Compression artifacts: {metrics.compression_artifacts:.2f}")
    print(f"    Flags: low_contrast={metrics.is_low_contrast}, blurry={metrics.is_blurry}, needs_enh={metrics.needs_enhancement}")


def generate_adaptive_configs(metrics: ImageMetrics) -> List[DenoiseConfig]:
    """
    Generate multiple denoising configurations based on image analysis.
    This is the intelligence layer that decides what techniques to apply.
    """
    configs = []
    
    # Base configuration
    base = DenoiseConfig(
        name="baseline",
        target_h=1900 if metrics.height < 1200 else 1700,
        min_scale=2.2 if metrics.height < 900 else 1.8,
        use_nlm=metrics.noise_level > 5.0,
        nlm_h=10.0,
        use_bilateral=True,
        bilateral_sigma_color=75.0,
        use_clahe=metrics.is_low_contrast,
        clahe_clip=2.0 if metrics.is_low_contrast else 1.5,
        sharpen_amount=0.3 if metrics.is_blurry else 0.0,
    )
    configs.append(base)
    
    # Salt & Pepper dominant noise
    if metrics.noise_type == NoiseType.SALT_PEPPER or (metrics.salt_ratio + metrics.pepper_ratio) > 0.015:
        configs.append(DenoiseConfig(
            name="salt_pepper_killer",
            target_h=base.target_h,
            min_scale=base.min_scale,
            use_median=True,
            median_ksize=5,
            median_iterations=2,
            use_morphology=True,
            morph_operation="open",
            morph_kernel_size=2,
            use_bilateral=True,
            bilateral_d=7,
            bilateral_sigma_color=50.0,
            bilateral_sigma_space=50.0,
            use_nlm=False,
            use_clahe=metrics.is_low_contrast,
            clahe_clip=2.5,
            sharpen_amount=0.4,
            min_comp_area=15,
        ))
    
    # Gaussian noise dominant
    if metrics.noise_type == NoiseType.GAUSSIAN or metrics.gaussian_noise > 0.2:
        # Aggressive NLM
        configs.append(DenoiseConfig(
            name="gaussian_hunter",
            target_h=base.target_h,
            min_scale=base.min_scale,
            denoise_stages=2,
            use_nlm=True,
            nlm_h=min(25.0, metrics.noise_std * 1.2),
            nlm_template=7,
            nlm_search=21,
            use_bilateral=True,
            bilateral_d=9,
            bilateral_sigma_color=90.0,
            bilateral_sigma_space=90.0,
            use_tv_denoise=_HAS_SKIMAGE,
            tv_weight=0.08,
            use_clahe=True,
            clahe_clip=2.5,
            sharpen_amount=0.5,
        ))
    
    # Speckle noise
    if metrics.noise_type == NoiseType.SPECKLE or metrics.speckle_noise > 0.3:
        configs.append(DenoiseConfig(
            name="speckle_annihilator",
            target_h=base.target_h,
            min_scale=base.min_scale,
            use_median=True,
            median_ksize=3,
            use_bilateral=True,
            bilateral_d=11,
            bilateral_sigma_color=100.0,
            bilateral_sigma_space=100.0,
            use_wiener=True,
            wiener_noise_var=0.02,
            use_frequency_filter=True,
            freq_cutoff_ratio=0.12,
            use_clahe=True,
            clahe_clip=2.0,
            sharpen_amount=0.6,
        ))
    
    # Mixed noise
    if metrics.noise_type == NoiseType.MIXED:
        configs.append(DenoiseConfig(
            name="mixed_assault",
            target_h=base.target_h,
            min_scale=base.min_scale,
            denoise_stages=3,
            use_median=True,
            median_ksize=3,
            use_nlm=True,
            nlm_h=15.0,
            use_bilateral=True,
            bilateral_sigma_color=80.0,
            use_morphology=True,
            morph_operation="both",
            morph_kernel_size=2,
            use_tv_denoise=_HAS_SKIMAGE,
            tv_weight=0.1,
            use_clahe=True,
            clahe_clip=2.8,
            sharpen_amount=0.5,
        ))
    
    # High noise scenario
    if metrics.noise_level > 15.0 or metrics.snr < 10.0:
        configs.append(DenoiseConfig(
            name="extreme_denoise",
            target_h=base.target_h,
            min_scale=base.min_scale,
            denoise_stages=3,
            use_nlm=True,
            nlm_h=30.0,
            nlm_template=9,
            nlm_search=25,
            use_bilateral=True,
            bilateral_d=11,
            bilateral_sigma_color=120.0,
            bilateral_sigma_space=120.0,
            use_median=True,
            median_ksize=5,
            use_tv_denoise=_HAS_SKIMAGE,
            tv_weight=0.15,
            use_clahe=True,
            clahe_clip=3.0,
            sharpen_amount=0.7,
        ))
    
    # Low contrast enhancement
    if metrics.is_low_contrast and metrics.dynamic_range < 60:
        configs.append(DenoiseConfig(
            name="contrast_booster",
            target_h=base.target_h,
            min_scale=base.min_scale,
            use_nlm=metrics.noise_level > 5.0,
            nlm_h=12.0,
            use_bilateral=True,
            bilateral_sigma_color=70.0,
            use_clahe=True,
            clahe_clip=3.5,
            clahe_tile=6,
            gamma=0.8 if metrics.mean > 140 else 1.2,
            use_hist_eq=True,
            sharpen_amount=0.6,
        ))
    
    # Blurry image recovery
    if metrics.is_blurry and metrics.laplacian_var < 80:
        configs.append(DenoiseConfig(
            name="blur_fighter",
            target_h=base.target_h,
            min_scale=base.min_scale,
            use_nlm=False,
            use_bilateral=True,
            bilateral_d=7,
            bilateral_sigma_color=60.0,
            bilateral_sigma_space=60.0,
            use_frequency_filter=True,
            freq_cutoff_ratio=0.10,
            use_clahe=True,
            clahe_clip=2.5,
            sharpen_amount=1.0,
            sharpen_sigma=0.8,
        ))
    
    # Clean image optimization (already good quality)
    if metrics.noise_type == NoiseType.CLEAN and metrics.noise_level < 5.0:
        configs.append(DenoiseConfig(
            name="gentle_polish",
            target_h=base.target_h,
            min_scale=base.min_scale,
            use_nlm=False,
            use_bilateral=True,
            bilateral_d=5,
            bilateral_sigma_color=40.0,
            bilateral_sigma_space=40.0,
            use_clahe=metrics.is_low_contrast,
            clahe_clip=1.8,
            sharpen_amount=0.2,
            threshold_method="sauvola",
            sauvola_k=0.15,
        ))
    
    return configs


def apply_frequency_filter(gray: np.ndarray, cutoff_ratio: float = 0.15) -> np.ndarray:
    """Apply low-pass filter in frequency domain to remove high-frequency noise"""
    h, w = gray.shape
    gray_f = gray.astype(np.float32)
    
    # FFT
    f_transform = fftshift(fft2(gray_f))
    
    # Create butterworth low-pass filter
    cy, cx = h // 2, w // 2
    cutoff = min(h, w) * cutoff_ratio
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((y - cy)**2 + (x - cx)**2)
    
    # Butterworth filter (smooth cutoff)
    order = 2
    filter_mask = 1 / (1 + (dist / cutoff) ** (2 * order))
    
    # Apply filter
    filtered = f_transform * filter_mask
    
    # Inverse FFT
    result = ifft2(ifftshift(filtered))
    result = np.real(result)
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    return result


def apply_wiener_filter(gray: np.ndarray, noise_var: float = 0.01) -> np.ndarray:
    """Apply Wiener filter for noise reduction"""
    gray_f = gray.astype(np.float32) / 255.0
    
    # Estimate local mean and variance
    local_mean = ndimage.uniform_filter(gray_f, size=5)
    local_var = ndimage.uniform_filter(gray_f**2, size=5) - local_mean**2
    local_var = np.maximum(local_var, 0)  # Ensure non-negative
    
    # Wiener filter
    result = local_mean + ((local_var - noise_var) / (local_var + 1e-10)) * (gray_f - local_mean)
    result = np.clip(result * 255.0, 0, 255).astype(np.uint8)
    
    return result


def apply_morphological_denoise(gray: np.ndarray, operation: str = "open", kernel_size: int = 2) -> np.ndarray:
    """Apply morphological operations for noise removal"""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    if operation == "open":
        return cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=1)
    elif operation == "close":
        return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=1)
    elif operation == "both":
        opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=1)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return gray


def apply_adaptive_denoise(gray: np.ndarray, cfg: DenoiseConfig, stage: int = 1) -> np.ndarray:
    """
    Apply multi-stage adaptive denoising based on configuration.
    Progressive strength if configured.
    """
    result = gray.copy()
    
    # Adjust strength for progressive multi-stage
    strength_mult = stage / float(cfg.denoise_stages) if cfg.denoise_stages > 1 else 1.0
    
    # Stage 1: Median filter (salt & pepper)
    if cfg.use_median:
        ksize = _ensure_odd(cfg.median_ksize)
        for _ in range(cfg.median_iterations):
            result = cv2.medianBlur(result, ksize)
    
    # Stage 2: Morphological (impulsive noise)
    if cfg.use_morphology:
        result = apply_morphological_denoise(result, cfg.morph_operation, cfg.morph_kernel_size)
    
    # Stage 3: Bilateral (edge-preserving)
    if cfg.use_bilateral:
        d = cfg.bilateral_d
        sigma_c = cfg.bilateral_sigma_color * strength_mult
        sigma_s = cfg.bilateral_sigma_space * strength_mult
        result = cv2.bilateralFilter(result, d, sigma_c, sigma_s)
    
    # Stage 4: Non-local means (textured noise)
    if cfg.use_nlm:
        h = cfg.nlm_h * strength_mult
        template = _ensure_odd(cfg.nlm_template)
        search = _ensure_odd(cfg.nlm_search)
        result = cv2.fastNlMeansDenoising(result, None, h=h, 
                                          templateWindowSize=template, 
                                          searchWindowSize=search)
    
    # Stage 5: Frequency domain (periodic/textured noise)
    if cfg.use_frequency_filter:
        result = apply_frequency_filter(result, cfg.freq_cutoff_ratio)
    
    # Stage 6: Wiener filter (signal estimation)
    if cfg.use_wiener:
        result = apply_wiener_filter(result, cfg.wiener_noise_var)
    
    # Stage 7: Total variation (piecewise smooth)
    if cfg.use_tv_denoise and _HAS_SKIMAGE:
        try:
            result_f = result.astype(np.float32) / 255.0
            result_f = denoise_tv_chambolle(result_f, weight=cfg.tv_weight * strength_mult)
            result = np.clip(result_f * 255.0, 0, 255).astype(np.uint8)
        except:
            pass
    
    # Stage 8: Gaussian smoothing (mild)
    if cfg.use_gaussian:
        ksize = _ensure_odd(cfg.gaussian_ksize)
        result = cv2.GaussianBlur(result, (ksize, ksize), cfg.gaussian_sigma)
    
    return result


def enhance_contrast(gray: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
    """Apply contrast enhancement techniques"""
    result = gray.copy()
    
    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    if cfg.use_clahe:
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, 
                                 tileGridSize=(cfg.clahe_tile, cfg.clahe_tile))
        result = clahe.apply(result)
    
    # Histogram equalization
    if cfg.use_hist_eq:
        result = cv2.equalizeHist(result)
    
    # Gamma correction
    if cfg.gamma != 1.0:
        inv_gamma = 1.0 / cfg.gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 
                          for i in range(256)]).astype(np.uint8)
        result = cv2.LUT(result, table)
    
    return result


def sharpen_image(gray: np.ndarray, amount: float = 0.5, sigma: float = 1.0) -> np.ndarray:
    """Apply unsharp masking for sharpening"""
    if amount <= 0:
        return gray
    
    # Gaussian blur
    ksize = _ensure_odd(int(6 * sigma + 1))
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    
    # Unsharp mask
    sharpened = cv2.addWeighted(gray, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def adaptive_threshold(gray: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
    """Apply adaptive thresholding based on configuration"""
    method = cfg.threshold_method
    
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    
    elif method == "adaptive":
        block = _ensure_odd(cfg.adaptive_block)
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block, cfg.adaptive_c)
    
    elif method == "sauvola" and _HAS_SKIMAGE:
        try:
            window = _ensure_odd(cfg.sauvola_window)
            thresh_map = threshold_sauvola(gray, window_size=window, k=cfg.sauvola_k)
            return (gray > thresh_map).astype(np.uint8) * 255
        except:
            pass
    
    elif method == "niblack" and _HAS_SKIMAGE:
        try:
            window = _ensure_odd(cfg.sauvola_window)
            thresh_map = threshold_niblack(gray, window_size=window, k=cfg.sauvola_k)
            return (gray > thresh_map).astype(np.uint8) * 255
        except:
            pass
    
    # Fallback to adaptive
    block = _ensure_odd(25)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 10)


def clean_binary(binary: np.ndarray, cfg: DenoiseConfig) -> np.ndarray:
    """Remove noise from binary image using connected components"""
    # Ensure text is BLACK on WHITE background (standard for OCR)
    # Check if background is darker (inverted)
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    
    # Connected components analysis
    # We expect WHITE text on BLACK background after inversion detection
    # Now we need to ensure text is BLACK on WHITE
    nb_components, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    
    # Create clean output - WHITE background
    clean = np.full_like(binary, 255, dtype=np.uint8)
    
    # Filter components
    for i in range(1, nb_components):
        area = stats[i, cv2.CC_STAT_AREA]
        height = stats[i, cv2.CC_STAT_HEIGHT]
        width = stats[i, cv2.CC_STAT_WIDTH]
        
        # Keep components that look like text
        if (area >= cfg.min_comp_area and 
            height >= cfg.min_comp_height and 
            width >= cfg.min_comp_width):
            clean[labels == i] = 0  # BLACK text on WHITE background
    
    # Minor morphological cleanup to connect broken characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2))
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Final check: Ensure we have BLACK text on WHITE background
    # Count black vs white pixels
    black_pixels = np.sum(clean == 0)
    white_pixels = np.sum(clean == 255)
    
    # Text should be minority (black pixels should be less than white)
    # If not, we need to invert
    if black_pixels > white_pixels:
        clean = cv2.bitwise_not(clean)
    
    return clean


def score_denoised_result(gray: np.ndarray, binary: np.ndarray, metrics: ImageMetrics) -> float:
    """
    Score the denoised result quality.
    Higher score = better result for OCR.
    """
    # Text mask (black pixels in binary)
    text_mask = binary == 0
    text_count = int(np.count_nonzero(text_mask))
    
    if text_count == 0:
        return -1e9
    
    # Text coverage (should be reasonable for documents)
    coverage = text_count / float(binary.size)
    target_coverage = 0.08  # Typical for documents
    coverage_score = -abs(coverage - target_coverage) * 100
    
    # Sharpness of text regions
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    text_sharpness = float(np.mean(np.abs(lap[text_mask])))
    
    # Contrast in text regions
    text_contrast = float(np.std(gray[text_mask]))
    
    # Background cleanness (low variance = clean)
    bg_mask = ~text_mask
    if np.count_nonzero(bg_mask) > 0:
        bg_variance = float(np.var(gray[bg_mask]))
        bg_score = -bg_variance * 0.1
    else:
        bg_score = 0.0
    
    # Edge strength in text
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    text_edges = float(np.mean(edge_mag[text_mask]))
    
    # Combined score
    score = (text_sharpness * 2.0 + 
             text_contrast * 0.5 + 
             text_edges * 1.0 + 
             bg_score +
             coverage_score)
    
    return score


def process_with_config(gray: np.ndarray, cfg: DenoiseConfig, 
                       metrics: ImageMetrics) -> Tuple[np.ndarray, np.ndarray, float]:
    """Process image with a specific configuration and return score"""
    # Upscale
    upscaled = gray.copy()
    h, w = gray.shape
    scale = max(cfg.min_scale, float(cfg.target_h) / max(1, h))
    if scale > 1.0:
        new_size = (int(w * scale), int(h * scale))
        upscaled = cv2.resize(gray, new_size, interpolation=cv2.INTER_LANCZOS4)
    
    # Multi-stage denoising
    denoised = upscaled.copy()
    for stage in range(1, cfg.denoise_stages + 1):
        denoised = apply_adaptive_denoise(denoised, cfg, stage)
    
    # Contrast enhancement
    enhanced = enhance_contrast(denoised, cfg)
    
    # Sharpening
    if cfg.sharpen_amount > 0:
        enhanced = sharpen_image(enhanced, cfg.sharpen_amount, cfg.sharpen_sigma)
    
    # Thresholding
    binary = adaptive_threshold(enhanced, cfg)
    
    # Clean binary
    binary_clean = clean_binary(binary, cfg)
    
    # Create enhanced grayscale that matches the binary quality
    # Apply the binary mask to create a clean grayscale with good contrast
    enhanced_final = np.full_like(enhanced, 255, dtype=np.uint8)  # White background
    text_mask = binary_clean == 0  # Black pixels are text
    
    # Make text regions dark but preserve some grayscale detail
    if np.any(text_mask):
        # Get text pixels from enhanced image
        text_pixels = enhanced[text_mask]
        # Darken them for better visibility (map to 0-80 range)
        darkened = np.clip(text_pixels * 0.3, 0, 80).astype(np.uint8)
        enhanced_final[text_mask] = darkened
    
    # Score
    score = score_denoised_result(enhanced_final, binary_clean, metrics)
    
    return enhanced_final, binary_clean, score


def intelligent_denoise(image_path: str, out_prefix: str, 
                       debug_dir: Optional[str] = None) -> Dict:
    """
    Main intelligent denoising pipeline.
    Analyzes image, generates adaptive configs, scores results, returns best.
    """
    # Load image
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input not found: {image_path}")
    
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Could not read input image")
    
    # Analyze image
    print("[*] Analyzing image...")
    metrics = compute_comprehensive_metrics(gray)
    print_metrics(metrics)
    
    # Generate adaptive configurations
    print("\n[*] Generating adaptive denoising strategies...")
    configs = generate_adaptive_configs(metrics)
    print(f"[i] Generated {len(configs)} configurations")
    
    # Process with each config
    results = []
    print("\n[*] Testing configurations...")
    
    for i, cfg in enumerate(configs):
        print(f"    [{i+1}/{len(configs)}] Testing '{cfg.name}'...", end=" ")
        try:
            enhanced, binary, score = process_with_config(gray, cfg, metrics)
            results.append((cfg, enhanced, binary, score))
            print(f"score={score:.2f}")
            
            # Save debug outputs
            if debug_dir:
                os.makedirs(debug_dir, exist_ok=True)
                base_name = os.path.basename(out_prefix) or "image"
                score_tag = f"{score:.1f}".replace("-", "m").replace(".", "p")
                
                enh_path = os.path.join(debug_dir, f"{base_name}_{cfg.name}_{score_tag}_enh.png")
                bin_path = os.path.join(debug_dir, f"{base_name}_{cfg.name}_{score_tag}_bin.png")
                
                cv2.imwrite(enh_path, enhanced)
                cv2.imwrite(bin_path, binary)
        
        except Exception as e:
            print(f"FAILED: {e}")
    
    if not results:
        raise ValueError("No configurations produced valid results")
    
    # Find best result
    results.sort(key=lambda x: x[3], reverse=True)
    best_cfg, best_enhanced, best_binary, best_score = results[0]
    
    print(f"\n[+] Best configuration: '{best_cfg.name}' (score={best_score:.2f})")
    
    # Save best results
    out_dir = os.path.dirname(out_prefix)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    out_enhanced = f"{out_prefix}_denoised.png"
    out_binary = f"{out_prefix}_binary.png"
    
    cv2.imwrite(out_enhanced, best_enhanced)
    cv2.imwrite(out_binary, best_binary)
    
    print(f"[i] Saved enhanced: {out_enhanced}")
    print(f"[i] Saved binary: {out_binary}")
    
    # Print all scores
    print("\n[i] All configuration scores:")
    for cfg, _, _, score in results:
        print(f"    {cfg.name:<25} {score:>8.2f}")
    
    return {
        "enhanced": out_enhanced,
        "binary": out_binary,
        "best_config": best_cfg.name,
        "best_score": best_score,
        "all_scores": [(cfg.name, score) for cfg, _, _, score in results],
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Intelligent adaptive denoising for OCR preprocessing"
    )
    parser.add_argument("input", help="Path to input image")
    parser.add_argument("output_prefix", help="Output file prefix (e.g., out/result)")
    parser.add_argument("--debug-dir", help="Directory to save all intermediate results")
    
    args = parser.parse_args()
    
    result = intelligent_denoise(args.input, args.output_prefix, args.debug_dir)
    
    print("\n[✓] Done!")
    print(f"[✓] Best method: {result['best_config']}")
    print(f"[✓] Quality score: {result['best_score']:.2f}")


if __name__ == "__main__":
    main()