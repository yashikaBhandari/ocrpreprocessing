"""
AI Deblurring Builder
Integrates AI-based deblurring into the enhancement pipeline
"""

from typing import Any, Dict
import numpy as np
from .ai_deblur import AIEnhancer
from ..enhancement.base import EnhancementComponent


class BaseEnhancementWrapper(EnhancementComponent):
    """Base component for enhancement pipeline"""
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        return image


class AIDeblurProcessor(EnhancementComponent):
    """AI-based deblurring using DeblurGAN/ESRGAN"""
    
    def __init__(self, component: EnhancementComponent):
        self._component = component
        try:
            self.enhancer = AIEnhancer(
                use_deblur=True,
                use_super_res=False,
                deblur_model='deblurgan',
                device='cpu'
            )
            self.ai_available = True
        except Exception as e:
            print(f"AI Deblurring not available: {e}")
            self.ai_available = False

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        # Apply previous component
        image = self._component.apply(image, params)
        
        if not self.ai_available:
            return image
        
        try:
            # Use AI deblurring
            enhanced, info = self.enhancer.enhance(image)
            if info.get('applied', False):
                print(f"AI Deblurring: Applied {len(info.get('stages', []))} enhancement(s)")
                return enhanced
        except Exception as e:
            print(f"AI deblurring failed: {e}")
        
        return image


class AIDeblurBuilder:
    """Builder for AI deblurring"""
    
    @staticmethod
    def from_config(config: Dict[str, Any]) -> EnhancementComponent:
        """
        Build AI deblurring processor from config
        
        Config options:
        - use_ai_deblur: bool (default: False) - Use AI-based deblurring
        - deblur_model: str (default: 'deblurgan') - Model to use
        - device: str (default: 'cpu') - Device for AI inference
        """
        base = BaseEnhancementWrapper()
        
        use_ai = config.get('params', {}).get('use_ai_deblur', False)
        
        if use_ai:
            return AIDeblurProcessor(base)
        
        return base
