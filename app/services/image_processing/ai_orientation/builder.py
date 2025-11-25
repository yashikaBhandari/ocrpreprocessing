"""
AI Orientation Detection Builder
Integrates AI-based orientation detection into the pipeline
"""

from typing import Any, Dict
import numpy as np
from .ai_orientation import AIOrientationDetector
from ..orientation.base import OrientationComponent


class BaseOrientationWrapper(OrientationComponent):
    """Base component for orientation pipeline"""
    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        return image


class AIOrientationProcessor(OrientationComponent):
    """AI-based orientation correction using CNN classifier"""
    
    def __init__(self, component: OrientationComponent):
        self._component = component
        try:
            self.detector = AIOrientationDetector(device='cpu')
            self.ai_available = True
        except Exception as e:
            print(f"AI Orientation not available: {e}")
            self.ai_available = False

    def apply(self, image: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
        # Apply previous component
        image = self._component.apply(image, params)
        
        if not self.ai_available:
            return image
        
        try:
            # Use AI orientation detection
            corrected, info = self.detector.correct_orientation(image)
            if info.get('applied', False):
                print(f"AI Orientation: Rotated {info.get('rotation', 0)}° (confidence: {info.get('confidence', 'N/A')})")
                return corrected
        except Exception as e:
            print(f"AI orientation failed: {e}")
        
        return image


class AIOrientationBuilder:
    """Builder for AI orientation detection"""
    
    @staticmethod
    def from_config(config: Dict[str, Any]) -> OrientationComponent:
        """
        Build AI orientation processor from config
        
        Config options:
        - use_ai: bool (default: True) - Use AI-based detection
        - device: str (default: 'cpu') - Device for AI inference
        """
        base = BaseOrientationWrapper()
        
        use_ai = config.get('params', {}).get('use_ai', True)
        
        if use_ai:
            return AIOrientationProcessor(base)
        
        return base
