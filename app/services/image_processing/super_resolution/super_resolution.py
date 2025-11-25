"""
Super-Resolution Module for OCR Preprocessing
Upscales low-quality images for better OCR accuracy
Supports multiple SR models: Real-ESRGAN, BSRGAN, SwinIR, HAT
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Literal
from pathlib import Path


class SuperResolution:
    """
    AI-based super-resolution for low-quality text images
    """
    
    def __init__(self,
                 model_type: Literal['realesrgan', 'bsrgan', 'swinir', 'hat', 'espcn'] = 'realesrgan',
                 model_path: Optional[str] = None,
                 scale: int = 2,
                 device: str = 'cpu',
                 tile_size: int = 400):
        """
        Initialize super-resolution model
        
        Args:
            model_type: Type of SR model
            model_path: Path to model weights
            scale: Upscaling factor (2 or 4)
            device: 'cpu' or 'cuda'
            tile_size: Tile size for processing large images
        """
        self.model_type = model_type
        self.model_path = model_path
        self.scale = scale
        self.device = device
        self.tile_size = tile_size
        self.model = None
        
        try:
            self._load_model()
        except Exception as e:
            print(f"Warning: Could not load {model_type}: {e}")
            print("Falling back to traditional upscaling")
    
    def _load_model(self):
        """Load the specified SR model"""
        if self.model_type in ['realesrgan', 'bsrgan']:
            self._load_realesrgan()
        elif self.model_type == 'swinir':
            self._load_swinir()
        elif self.model_type == 'hat':
            self._load_hat()
        elif self.model_type == 'espcn':
            self._load_opencv_espcn()
    
    def _load_realesrgan(self):
        """Load Real-ESRGAN or BSRGAN model"""
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            
            # RRDBNet architecture
            model = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=self.scale
            )
            
            # Select model weights
            if self.model_type == 'realesrgan':
                if self.scale == 2:
                    model_name = 'RealESRGAN_x2plus.pth'
                else:
                    model_name = 'RealESRGAN_x4plus.pth'
            else:  # bsrgan
                model_name = f'BSRGAN_x{self.scale}.pth'
            
            # Model path
            if self.model_path and Path(self.model_path).exists():
                weights_path = self.model_path
            else:
                weights_path = None  # Will auto-download
            
            # Create upsampler
            self.model = RealESRGANer(
                scale=self.scale,
                model_path=weights_path,
                model=model,
                tile=self.tile_size,
                tile_pad=10,
                pre_pad=0,
                half=False,
                device=self.device
            )
            
            print(f"✓ Loaded {self.model_type} x{self.scale} model")
            
        except ImportError:
            print("Real-ESRGAN not installed: pip install realesrgan")
            self._load_opencv_espcn()
    
    def _load_swinir(self):
        """Load SwinIR model (Transformer-based SR)"""
        try:
            import torch
            import torch.nn as nn
            
            # Simplified SwinIR architecture
            class SwinIR(nn.Module):
                def __init__(self, upscale=2, in_chans=3, img_size=64, window_size=8,
                            img_range=1., embed_dim=96, depths=[6, 6, 6, 6],
                            num_heads=[6, 6, 6, 6]):
                    super(SwinIR, self).__init__()
                    self.window_size = window_size
                    self.upscale = upscale
                    
                    # Shallow feature extraction
                    self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)
                    
                    # Deep feature extraction (simplified)
                    self.layers = nn.ModuleList([
                        nn.Conv2d(embed_dim, embed_dim, 3, 1, 1) for _ in range(6)
                    ])
                    self.norm = nn.LayerNorm(embed_dim)
                    
                    # Reconstruction
                    self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
                    
                    # Upsampler
                    self.conv_before_upsample = nn.Sequential(
                        nn.Conv2d(embed_dim, 64, 3, 1, 1),
                        nn.LeakyReLU(inplace=True)
                    )
                    self.upsample = nn.Sequential(
                        nn.Conv2d(64, 64 * (upscale ** 2), 3, 1, 1),
                        nn.PixelShuffle(upscale),
                    )
                    self.conv_last = nn.Conv2d(64, in_chans, 3, 1, 1)
                
                def forward(self, x):
                    x = self.conv_first(x)
                    res = x
                    
                    for layer in self.layers:
                        x = layer(x) + x
                    
                    x = self.conv_after_body(x) + res
                    x = self.conv_before_upsample(x)
                    x = self.upsample(x)
                    x = self.conv_last(x)
                    return x
            
            self.model = SwinIR(upscale=self.scale)
            
            if self.model_path and Path(self.model_path).exists():
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                print(f"✓ Loaded SwinIR x{self.scale} model")
            else:
                print("SwinIR: No pre-trained weights, using random initialization")
            
            self.model.eval()
            
        except ImportError:
            print("PyTorch not available for SwinIR")
            self._load_opencv_espcn()
    
    def _load_hat(self):
        """Load HAT (Hybrid Attention Transformer) model"""
        try:
            import torch
            import torch.nn as nn
            
            # Simplified HAT architecture
            class HAT(nn.Module):
                def __init__(self, upscale=2, in_chans=3, embed_dim=96):
                    super(HAT, self).__init__()
                    self.upscale = upscale
                    
                    # Feature extraction
                    self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)
                    
                    # Transformer blocks (simplified)
                    self.blocks = nn.Sequential(*[
                        nn.Sequential(
                            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
                        ) for _ in range(6)
                    ])
                    
                    # Upsampling
                    self.upsampler = nn.Sequential(
                        nn.Conv2d(embed_dim, 64 * (upscale ** 2), 3, 1, 1),
                        nn.PixelShuffle(upscale),
                        nn.Conv2d(64, in_chans, 3, 1, 1)
                    )
                
                def forward(self, x):
                    x = self.conv_first(x)
                    res = x
                    
                    for block in self.blocks:
                        x = block(x) + x
                    
                    x = x + res
                    x = self.upsampler(x)
                    return x
            
            self.model = HAT(upscale=self.scale)
            
            if self.model_path and Path(self.model_path).exists():
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                print(f"✓ Loaded HAT x{self.scale} model")
            else:
                print("HAT: No pre-trained weights, using random initialization")
            
            self.model.eval()
            
        except ImportError:
            print("PyTorch not available for HAT")
            self._load_opencv_espcn()
    
    def _load_opencv_espcn(self):
        """Load OpenCV ESPCN model as fallback"""
        try:
            from cv2 import dnn_superres
            
            self.model = dnn_superres.DnnSuperResImpl_create()
            
            if self.model_path and Path(self.model_path).exists():
                self.model.readModel(self.model_path)
                self.model.setModel("espcn", self.scale)
                self.model_type = 'espcn'
                print(f"✓ Loaded OpenCV ESPCN x{self.scale}")
            else:
                # No model available, use bicubic
                self.model = None
                self.model_type = 'bicubic'
                print("Using bicubic interpolation (no SR model available)")
                
        except Exception:
            self.model = None
            self.model_type = 'bicubic'
    
    def _upscale_realesrgan(self, image: np.ndarray) -> np.ndarray:
        """Upscale using Real-ESRGAN"""
        try:
            output, _ = self.model.enhance(image, outscale=self.scale)
            return output
        except Exception as e:
            print(f"Real-ESRGAN failed: {e}")
            return self._upscale_bicubic(image)
    
    def _upscale_swinir_hat(self, image: np.ndarray) -> np.ndarray:
        """Upscale using SwinIR or HAT"""
        try:
            import torch
            
            # Prepare input
            img = image.astype(np.float32) / 255.0
            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            img_tensor = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
            img_tensor = img_tensor.unsqueeze(0).to(self.device)
            
            # Inference
            with torch.no_grad():
                output = self.model(img_tensor)
            
            # Post-process
            output = output.squeeze(0).cpu().numpy()
            output = np.transpose(output, (1, 2, 0))
            output = (output * 255.0).clip(0, 255).astype(np.uint8)
            
            return output
            
        except Exception as e:
            print(f"{self.model_type} failed: {e}")
            return self._upscale_bicubic(image)
    
    def _upscale_espcn(self, image: np.ndarray) -> np.ndarray:
        """Upscale using OpenCV ESPCN"""
        try:
            return self.model.upsample(image)
        except Exception as e:
            print(f"ESPCN failed: {e}")
            return self._upscale_bicubic(image)
    
    def _upscale_bicubic(self, image: np.ndarray) -> np.ndarray:
        """Fallback bicubic upscaling with sharpening"""
        h, w = image.shape[:2]
        upscaled = cv2.resize(image, (w * self.scale, h * self.scale),
                             interpolation=cv2.INTER_CUBIC)
        
        # Adaptive sharpening
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]]) / 1.0
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        
        # Blend
        result = cv2.addWeighted(upscaled, 0.6, sharpened, 0.4, 0)
        
        return result
    
    def upscale(self, image: np.ndarray, 
                auto_detect: bool = True,
                min_resolution: int = 800) -> Tuple[np.ndarray, dict]:
        """
        Upscale image using configured SR model
        
        Args:
            image: Input image
            auto_detect: Whether to auto-detect if upscaling is needed
            min_resolution: Minimum resolution threshold
            
        Returns:
            Tuple of (upscaled_image, processing_info)
        """
        h, w = image.shape[:2]
        
        # Auto-detect if upscaling needed
        if auto_detect:
            if min(h, w) >= min_resolution:
                return image, {
                    'applied': False,
                    'reason': 'Resolution sufficient',
                    'original_size': (h, w),
                    'threshold': min_resolution
                }
        
        # Apply SR model
        if self.model_type in ['realesrgan', 'bsrgan']:
            result = self._upscale_realesrgan(image)
        elif self.model_type in ['swinir', 'hat']:
            result = self._upscale_swinir_hat(image)
        elif self.model_type == 'espcn':
            result = self._upscale_espcn(image)
        else:
            result = self._upscale_bicubic(image)
        
        info = {
            'applied': True,
            'model_type': self.model_type,
            'scale': self.scale,
            'original_size': (h, w),
            'upscaled_size': result.shape[:2],
            'scale_factor_applied': result.shape[0] / h
        }
        
        return result, info
    
    def is_low_quality(self, image: np.ndarray, 
                       min_resolution: int = 800,
                       check_blur: bool = True,
                       blur_threshold: float = 100.0) -> Tuple[bool, dict]:
        """
        Detect if image is low quality and needs SR
        
        Args:
            image: Input image
            min_resolution: Minimum acceptable resolution
            check_blur: Whether to check for blur
            blur_threshold: Laplacian variance threshold for blur
            
        Returns:
            Tuple of (needs_sr, quality_metrics)
        """
        h, w = image.shape[:2]
        
        metrics = {
            'resolution': min(h, w),
            'size': (h, w),
            'needs_upscaling': False,
            'is_blurry': False,
            'overall_low_quality': False
        }
        
        # Check resolution
        if min(h, w) < min_resolution:
            metrics['needs_upscaling'] = True
        
        # Check blur
        if check_blur:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            metrics['blur_score'] = laplacian_var
            
            if laplacian_var < blur_threshold:
                metrics['is_blurry'] = True
        
        # Overall assessment
        metrics['overall_low_quality'] = metrics['needs_upscaling'] or metrics['is_blurry']
        
        return metrics['overall_low_quality'], metrics
