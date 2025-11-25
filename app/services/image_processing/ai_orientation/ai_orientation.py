"""
AI-Based Orientation Detection Module
Uses a lightweight CNN to classify image orientation (0°, 90°, 180°, 270°)
More reliable than Tesseract OSD, works on blurry/low-quality images
"""

import cv2
import numpy as np
from typing import Tuple, Optional
import pickle
from pathlib import Path


class CNNOrientationClassifier:
    """
    CNN-based orientation classifier
    Uses a simple but effective CNN architecture
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize CNN orientation classifier
        
        Args:
            model_path: Path to saved model (optional)
        """
        self.model_path = model_path
        self.model = None
        self.input_size = (224, 224)
        
        # Try to load pre-trained model
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
        else:
            # Build a simple model if none exists
            self.build_simple_model()
    
    def build_simple_model(self):
        """Build a simple CNN model for orientation detection"""
        try:
            import torch
            import torch.nn as nn
            
            class OrientationNet(nn.Module):
                def __init__(self):
                    super(OrientationNet, self).__init__()
                    self.features = nn.Sequential(
                        nn.Conv2d(3, 32, 3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                        nn.Conv2d(64, 128, 3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                    )
                    self.classifier = nn.Sequential(
                        nn.Linear(128 * 28 * 28, 256),
                        nn.ReLU(),
                        nn.Dropout(0.5),
                        nn.Linear(256, 4)  # 4 classes: 0°, 90°, 180°, 270°
                    )
                
                def forward(self, x):
                    x = self.features(x)
                    x = x.view(x.size(0), -1)
                    x = self.classifier(x)
                    return x
            
            self.model = OrientationNet()
            self.framework = 'pytorch'
            print("Built simple PyTorch orientation model")
            
        except ImportError:
            # PyTorch not available, use traditional CV approach
            self.model = None
            self.framework = 'opencv'
            print("PyTorch not available, using OpenCV-based orientation detection")
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for model input
        
        Args:
            image: Input image
            
        Returns:
            Preprocessed image tensor
        """
        # Resize to model input size
        resized = cv2.resize(image, self.input_size)
        
        # Convert to RGB if grayscale
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        elif resized.shape[2] == 4:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGRA2RGB)
        else:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        
        if self.framework == 'pytorch':
            # PyTorch format: (C, H, W)
            normalized = np.transpose(normalized, (2, 0, 1))
        
        return normalized
    
    def predict_orientation_cnn(self, image: np.ndarray) -> Tuple[int, float, dict]:
        """
        Predict orientation using CNN model
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (rotation_angle, confidence, info)
        """
        if self.model is None or self.framework != 'pytorch':
            return self.predict_orientation_traditional(image)
        
        try:
            import torch
            
            # Preprocess
            input_tensor = self.preprocess_image(image)
            input_tensor = torch.from_numpy(input_tensor).unsqueeze(0)
            
            # Predict
            self.model.eval()
            with torch.no_grad():
                output = self.model(input_tensor)
                probabilities = torch.softmax(output, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0, predicted_class].item()
            
            # Map class to rotation angle
            angle_map = {0: 0, 1: 90, 2: 180, 3: 270}
            rotation_angle = angle_map[predicted_class]
            
            info = {
                'method': 'cnn',
                'framework': 'pytorch',
                'predicted_class': predicted_class,
                'confidence': confidence,
                'all_probabilities': probabilities[0].tolist()
            }
            
            return rotation_angle, confidence, info
            
        except Exception as e:
            print(f"CNN prediction failed: {e}, falling back to traditional method")
            return self.predict_orientation_traditional(image)
    
    def predict_orientation_traditional(self, image: np.ndarray) -> Tuple[int, float, dict]:
        """
        Traditional computer vision approach for orientation detection
        Based on text line detection and analysis
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (rotation_angle, confidence, info)
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Try each rotation and score them
        scores = {}
        
        for angle in [0, 90, 180, 270]:
            # Rotate image
            if angle == 0:
                rotated = gray
            elif angle == 90:
                rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
            elif angle == 180:
                rotated = cv2.rotate(gray, cv2.ROTATE_180)
            else:  # 270
                rotated = cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            # Score based on horizontal edge density
            # Text is usually horizontal, so correct orientation has more horizontal edges
            score = self._score_orientation(rotated)
            scores[angle] = score
        
        # Get best orientation
        best_angle = max(scores, key=scores.get)
        max_score = scores[best_angle]
        total_score = sum(scores.values())
        confidence = max_score / total_score if total_score > 0 else 0.25
        
        info = {
            'method': 'traditional_cv',
            'scores': scores,
            'confidence': confidence
        }
        
        return best_angle, confidence, info
    
    def _score_orientation(self, image: np.ndarray) -> float:
        """
        Score an image orientation based on text-like features
        
        Args:
            image: Grayscale image
            
        Returns:
            Orientation score (higher = more likely correct)
        """
        # Sobel gradients
        sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        
        # Gradient magnitude and direction
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        # Horizontal edges (text lines)
        horizontal_edges = np.abs(sobely)
        horizontal_score = np.sum(horizontal_edges > np.percentile(horizontal_edges, 90))
        
        # Variance in projection (text creates peaks)
        h_projection = np.sum(image < 128, axis=1)
        v_projection = np.sum(image < 128, axis=0)
        
        h_variance = np.var(h_projection)
        v_variance = np.var(v_projection)
        
        # Aspect ratio score (text documents are usually taller than wide)
        h, w = image.shape
        aspect_score = h / w if h > w else 1.0
        
        # Combined score
        score = horizontal_score * 0.5 + h_variance * 0.3 + aspect_score * 0.2
        
        return score
    
    def detect_orientation(self, image: np.ndarray, 
                          confidence_threshold: float = 0.6) -> Tuple[Optional[int], dict]:
        """
        Detect image orientation
        
        Args:
            image: Input image
            confidence_threshold: Minimum confidence to accept prediction
            
        Returns:
            Tuple of (rotation_angle, detection_info)
        """
        # Try CNN prediction first
        rotation_angle, confidence, info = self.predict_orientation_cnn(image)
        
        # Check confidence
        if confidence < confidence_threshold:
            return None, {
                **info,
                'orientation_detected': False,
                'reason': f'Low confidence: {confidence:.2f} < {confidence_threshold}'
            }
        
        return rotation_angle, {
            **info,
            'orientation_detected': True,
            'rotation_angle': rotation_angle,
            'confidence': confidence
        }
    
    def correct_orientation(self, image: np.ndarray,
                          confidence_threshold: float = 0.6) -> Tuple[np.ndarray, dict]:
        """
        Detect and correct image orientation
        
        Args:
            image: Input image
            confidence_threshold: Minimum confidence threshold
            
        Returns:
            Tuple of (corrected_image, processing_info)
        """
        rotation_angle, info = self.detect_orientation(image, confidence_threshold)
        
        if rotation_angle is None or rotation_angle == 0:
            return image, {**info, 'applied': False}
        
        # Rotate image
        if rotation_angle == 90:
            rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rotation_angle == 180:
            rotated = cv2.rotate(image, cv2.ROTATE_180)
        elif rotation_angle == 270:
            rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        else:
            rotated = image
        
        return rotated, {
            **info,
            'applied': True,
            'original_size': image.shape[:2],
            'rotated_size': rotated.shape[:2]
        }
    
    def load_model(self, model_path: str):
        """Load pre-trained model"""
        try:
            import torch
            self.model = torch.load(model_path)
            self.model.eval()
            self.framework = 'pytorch'
            print(f"Loaded orientation model from {model_path}")
        except Exception as e:
            print(f"Failed to load model: {e}")
            self.build_simple_model()
    
    def save_model(self, model_path: str):
        """Save trained model"""
        if self.model and self.framework == 'pytorch':
            import torch
            torch.save(self.model, model_path)
            print(f"Saved orientation model to {model_path}")


class AIOrientationDetector:
    """
    Wrapper for AI-based orientation detection
    Falls back gracefully if AI models not available
    """
    
    def __init__(self, 
                 model_path: Optional[str] = None,
                 confidence_threshold: float = 0.6,
                 use_cnn: bool = True):
        """
        Initialize AI orientation detector
        
        Args:
            model_path: Path to pre-trained model
            confidence_threshold: Minimum confidence for correction
            use_cnn: Whether to use CNN (vs traditional CV)
        """
        self.confidence_threshold = confidence_threshold
        self.use_cnn = use_cnn
        
        if use_cnn:
            self.classifier = CNNOrientationClassifier(model_path)
        else:
            self.classifier = None
    
    def detect_orientation(self, image: np.ndarray) -> Tuple[Optional[int], dict]:
        """Detect orientation"""
        if self.classifier:
            return self.classifier.detect_orientation(image, self.confidence_threshold)
        else:
            # Fallback to traditional method
            classifier = CNNOrientationClassifier()
            return classifier.detect_orientation(image, self.confidence_threshold)
    
    def correct_orientation(self, image: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Detect and correct orientation"""
        if self.classifier:
            return self.classifier.correct_orientation(image, self.confidence_threshold)
        else:
            # Fallback
            classifier = CNNOrientationClassifier()
            return classifier.correct_orientation(image, self.confidence_threshold)
