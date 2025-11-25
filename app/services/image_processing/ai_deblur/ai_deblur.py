"""
AI-Based Deblurring and Super-Resolution Module
Supports multiple models: ESRGAN, DeblurGAN-v2, Real-ESRGAN, BSRGAN
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Literal
from pathlib import Path


class AIDeblurrer:
    """
    AI-based image deblurring and super-resolution
    Supports multiple state-of-the-art models
    """
    
    def __init__(self,
                 model_type: Literal['esrgan', 'realesrgan', 'bsrgan', 'deblurgan'] = 'realesrgan',
                 model_path: Optional[str] = None,
                 scale: int = 2,
                 device: str = 'cpu'):
        """
        Initialize AI deblurrer
        
        Args:
            model_type: Type of model to use
            model_path: Path to model weights
            scale: Upscaling factor (2 or 4)
            device: 'cpu' or 'cuda'
        """
        self.model_type = model_type
        self.model_path = model_path
        self.scale = scale
        self.device = device
        self.model = None
        
        # Try to load model
        try:
            self._load_model()
        except Exception as e:
            print(f"Warning: Could not load {model_type} model: {e}")
            print("Falling back to traditional deblurring")
    
    def _load_model(self):
        """Load the specified model"""
        if self.model_type in ['esrgan', 'realesrgan', 'bsrgan']:
            self._load_esrgan_model()
        elif self.model_type == 'deblurgan':
            self._load_deblurgan_model()
    
    def _load_esrgan_model(self):
        """Load ESRGAN/Real-ESRGAN model"""
        try:
            # Try Real-ESRGAN package
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            
            # Model configuration
            if self.model_type == 'realesrgan':
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, 
                               num_block=23, num_grow_ch=32, scale=self.scale)
                model_name = 'RealESRGAN_x2plus' if self.scale == 2 else 'RealESRGAN_x4plus'
            elif self.model_type == 'bsrgan':
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                               num_block=23, num_grow_ch=32, scale=self.scale)
                model_name = 'BSRGANx2' if self.scale == 2 else 'BSRGANx4'
            else:  # esrgan
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                               num_block=23, num_grow_ch=32, scale=self.scale)
                model_name = 'ESRGANx2' if self.scale == 2 else 'ESRGANx4'
            
            # Initialize upsampler
            if self.model_path and Path(self.model_path).exists():
                model_path = self.model_path
            else:
                # Try to download from official repo
                model_path = None
            
            self.model = RealESRGANer(
                scale=self.scale,
                model_path=model_path,
                model=model,
                tile=400,  # Tile size for large images
                tile_pad=10,
                pre_pad=0,
                half=False,  # Use FP32
                device=self.device
            )
            
            print(f"Loaded {model_name} model successfully")
            
        except ImportError:
            print("Real-ESRGAN package not installed. Install with: pip install realesrgan")
            print("Falling back to OpenCV-based super-resolution")
            self._load_opencv_sr_model()
    
    def _load_opencv_sr_model(self):
        """Load OpenCV DNN Super-Resolution as fallback"""
        try:
            from cv2 import dnn_superres
            
            # Create SR object
            self.model = dnn_superres.DnnSuperResImpl_create()
            
            # Try to load ESPCN model (lightweight)
            model_name = f"ESPCN_x{self.scale}.pb"
            if self.model_path and Path(self.model_path).exists():
                self.model.readModel(self.model_path)
                self.model.setModel("espcn", self.scale)
                print(f"Loaded OpenCV ESPCN x{self.scale} model")
                self.model_type = 'opencv_espcn'
            else:
                print("No OpenCV SR model found, using bicubic upscaling")
                self.model = None
                self.model_type = 'bicubic'
                
        except Exception as e:
            print(f"OpenCV SR failed: {e}, using bicubic")
            self.model = None
            self.model_type = 'bicubic'
    
    def _load_deblurgan_model(self):
        """Load DeblurGAN-v2 model"""
        try:
            import torch
            import torch.nn as nn
            
            # Simple DeblurGAN architecture (simplified version)
            class DeblurGAN(nn.Module):
                def __init__(self):
                    super(DeblurGAN, self).__init__()
                    # Encoder
                    self.encoder = nn.Sequential(
                        nn.Conv2d(3, 64, 7, padding=3),
                        nn.ReLU(),
                        nn.Conv2d(64, 128, 3, stride=2, padding=1),
                        nn.ReLU(),
                        nn.Conv2d(128, 256, 3, stride=2, padding=1),
                        nn.ReLU(),
                    )
                    # Residual blocks
                    self.residual = nn.Sequential(*[
                        self._residual_block(256) for _ in range(9)
                    ])
                    # Decoder
                    self.decoder = nn.Sequential(
                        nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
                        nn.ReLU(),
                        nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
                        nn.ReLU(),
                        nn.Conv2d(64, 3, 7, padding=3),
                        nn.Tanh()
                    )
                
                def _residual_block(self, channels):
                    return nn.Sequential(
                        nn.Conv2d(channels, channels, 3, padding=1),
                        nn.ReLU(),
                        nn.Conv2d(channels, channels, 3, padding=1),
                    )
                
                def forward(self, x):
                    x = self.encoder(x)
                    x = x + self.residual(x)
                    x = self.decoder(x)
                    return x
            
            self.model = DeblurGAN()
            
            if self.model_path and Path(self.model_path).exists():
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                print("Loaded DeblurGAN model")
            else:
                print("No pre-trained DeblurGAN weights found, using untrained model")
            
            self.model.eval()
            
        except ImportError:
            print("PyTorch not available for DeblurGAN")
            self.model = None
    
    def enhance_esrgan(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image using ESRGAN/Real-ESRGAN
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Enhanced image
        """
        if self.model is None:
            return self._fallback_enhance(image)
        
        try:
            # Real-ESRGAN expects BGR input
            output, _ = self.model.enhance(image, outscale=self.scale)
            return output
            
        except Exception as e:
            print(f"ESRGAN enhancement failed: {e}")
            return self._fallback_enhance(image)
    
    def enhance_deblurgan(self, image: np.ndarray) -> np.ndarray:
        """
        Deblur image using DeblurGAN
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Deblurred image
        """
        if self.model is None:
            return self._fallback_enhance(image)
        
        try:
            import torch
            
            # Convert to RGB and normalize
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            input_tensor = rgb.astype(np.float32) / 127.5 - 1.0  # Normalize to [-1, 1]
            input_tensor = np.transpose(input_tensor, (2, 0, 1))
            input_tensor = torch.from_numpy(input_tensor).unsqueeze(0)
            
            # Inference
            with torch.no_grad():
                output = self.model(input_tensor)
            
            # Convert back
            output = output.squeeze(0).cpu().numpy()
            output = np.transpose(output, (1, 2, 0))
            output = ((output + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            
            return output
            
        except Exception as e:
            print(f"DeblurGAN enhancement failed: {e}")
            return self._fallback_enhance(image)
    
    def enhance_opencv_sr(self, image: np.ndarray) -> np.ndarray:
        """
        Super-resolve using OpenCV DNN SR
        
        Args:
            image: Input image
            
        Returns:
            Super-resolved image
        """
        if self.model is None or self.model_type == 'bicubic':
            return self._fallback_enhance(image)
        
        try:
            result = self.model.upsample(image)
            return result
        except Exception as e:
            print(f"OpenCV SR failed: {e}")
            return self._fallback_enhance(image)
    
    def _fallback_enhance(self, image: np.ndarray) -> np.ndarray:
        """
        Fallback enhancement using traditional methods
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        # Bicubic upscaling
        h, w = image.shape[:2]
        upscaled = cv2.resize(image, (w * self.scale, h * self.scale), 
                            interpolation=cv2.INTER_CUBIC)
        
        # Sharpening
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        
        # Blend original and sharpened
        enhanced = cv2.addWeighted(upscaled, 0.5, sharpened, 0.5, 0)
        
        return enhanced
    
    def enhance(self, image: np.ndarray, auto_scale: bool = False) -> Tuple[np.ndarray, dict]:
        """
        Enhance image using configured model
        
        Args:
            image: Input image
            auto_scale: Whether to automatically determine if upscaling is needed
            
        Returns:
            Tuple of (enhanced_image, processing_info)
        """
        # Check if enhancement needed
        if auto_scale:
            h, w = image.shape[:2]
            # Only upscale if image is small
            if h >= 1000 or w >= 1000:
                return image, {
                    'applied': False,
                    'reason': 'Image resolution sufficient',
                    'original_size': (h, w)
                }
        
        # Apply model
        if self.model_type in ['esrgan', 'realesrgan', 'bsrgan']:
            enhanced = self.enhance_esrgan(image)
        elif self.model_type == 'deblurgan':
            enhanced = self.enhance_deblurgan(image)
        elif self.model_type == 'opencv_espcn':
            enhanced = self.enhance_opencv_sr(image)
        else:
            enhanced = self._fallback_enhance(image)
        
        info = {
            'applied': True,
            'model_type': self.model_type,
            'scale': self.scale,
            'original_size': image.shape[:2],
            'enhanced_size': enhanced.shape[:2]
        }
        
        return enhanced, info


class AIEnhancer:
    """
    Combined AI enhancement: deblurring + super-resolution
    """
    
    def __init__(self,
                 use_deblur: bool = True,
                 use_super_res: bool = True,
                 deblur_model: str = 'deblurgan',
                 sr_model: str = 'realesrgan',
                 scale: int = 2,
                 device: str = 'cpu'):
        """
        Initialize AI enhancer
        
        Args:
            use_deblur: Whether to apply deblurring
            use_super_res: Whether to apply super-resolution
            deblur_model: Deblurring model type
            sr_model: Super-resolution model type
            scale: Upscaling factor
            device: Computing device
        """
        self.use_deblur = use_deblur
        self.use_super_res = use_super_res
        
        # Initialize deblurrer
        if use_deblur:
            try:
                self.deblurrer = AIDeblurrer(model_type=deblur_model, device=device)
            except:
                print("Deblurring not available")
                self.deblurrer = None
        else:
            self.deblurrer = None
        
        # Initialize super-resolver
        if use_super_res:
            try:
                self.super_resolver = AIDeblurrer(model_type=sr_model, scale=scale, device=device)
            except:
                print("Super-resolution not available")
                self.super_resolver = None
        else:
            self.super_resolver = None
    
    def enhance(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Apply full AI enhancement pipeline
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (enhanced_image, processing_info)
        """
        current = image.copy()
        info = {'stages': []}
        
        # Step 1: Deblurring
        if self.deblurrer and self.use_deblur:
            current, deblur_info = self.deblurrer.enhance(current, auto_scale=False)
            info['stages'].append({'deblur': deblur_info})
        
        # Step 2: Super-resolution
        if self.super_resolver and self.use_super_res:
            current, sr_info = self.super_resolver.enhance(current, auto_scale=True)
            info['stages'].append({'super_resolution': sr_info})
        
        info['applied'] = len(info['stages']) > 0
        info['original_size'] = image.shape[:2]
        info['final_size'] = current.shape[:2]
        
        return current, info
