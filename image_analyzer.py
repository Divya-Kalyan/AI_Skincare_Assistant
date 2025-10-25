"""
Core image analysis module for facial detection and skin condition analysis.
Provides functionality to detect and analyze various skin conditions from facial images.
"""

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SeverityLevel(Enum):
    """Enum for severity levels of skin conditions."""
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"

@dataclass
class SkinCondition:
    """Data class representing a detected skin condition."""
    condition_type: str
    confidence: float
    severity: SeverityLevel
    location: Tuple[int, int, int, int]  # (x, y, width, height)
    description: str

class FacialAnalyzer:
    """Core class for analyzing facial images and detecting skin conditions."""
    
    def __init__(self):
        """Initialize the facial analyzer with MediaPipe and OpenCV components."""
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )
        
    def detect_face(self, image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect face in the image and return bounding box coordinates.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Tuple of (x, y, width, height) or None if no face detected
        """
        try:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb_image)
            
            if results.detections:
                detection = results.detections[0]  # Use first detected face
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = image.shape
                
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                return (x, y, width, height)
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
        
        return None
    
    def analyze_skin_texture(self, face_region: np.ndarray) -> Dict[str, float]:
        """
        Analyze skin texture to detect irregularities and roughness.
        
        Args:
            face_region: Cropped face region as numpy array
            
        Returns:
            Dictionary with texture analysis results
        """
        gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        
        # Calculate texture measures
        # Variance of Laplacian (measure of sharpness/texture)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Standard deviation (measure of contrast/texture variation)
        mean, std_dev = cv2.meanStdDev(gray)
        texture_variation = std_dev[0][0]
        
        # Local Binary Pattern approximation
        # Calculate gradients in different directions
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        avg_gradient = np.mean(gradient_magnitude)
        
        return {
            'texture_roughness': laplacian_var / 1000,  # Normalized
            'texture_variation': texture_variation / 255,  # Normalized
            'edge_density': avg_gradient / 255  # Normalized
        }
    
    def detect_blemishes_and_acne(self, face_region: np.ndarray) -> List[SkinCondition]:
        """
        Detect blemishes and acne using color and texture analysis.
        
        Args:
            face_region: Cropped face region as numpy array
            
        Returns:
            List of detected blemishes and acne conditions
        """
        conditions = []
        
        # Convert to different color spaces for better analysis
        hsv = cv2.cvtColor(face_region, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(face_region, cv2.COLOR_BGR2LAB)
        
        # Create mask for reddish areas (potential acne/blemishes)
        # HSV ranges for reddish skin issues
        lower_red1 = np.array([0, 50, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 50, 50])
        upper_red2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = cv2.bitwise_or(mask1, mask2)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours of potential blemishes
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 10 < area < 500:  # Filter by reasonable blemish size
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate confidence based on area and color intensity
                roi = red_mask[y:y+h, x:x+w]
                intensity = np.mean(roi) / 255
                confidence = min(0.9, intensity * (area / 100))
                
                # Determine severity based on size and intensity
                if area > 200 or intensity > 0.8:
                    severity = SeverityLevel.SEVERE
                elif area > 100 or intensity > 0.6:
                    severity = SeverityLevel.MODERATE
                else:
                    severity = SeverityLevel.MILD
                
                condition = SkinCondition(
                    condition_type="blemish" if area < 150 else "acne",
                    confidence=confidence,
                    severity=severity,
                    location=(x, y, w, h),
                    description=f"{'Large' if area > 150 else 'Small'} inflammatory lesion detected"
                )
                conditions.append(condition)
        
        return conditions
    
    def detect_wrinkles(self, face_region: np.ndarray) -> List[SkinCondition]:
        """
        Detect wrinkles using edge detection and line analysis.
        
        Args:
            face_region: Cropped face region as numpy array
            
        Returns:
            List of detected wrinkle conditions
        """
        conditions = []
        gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Use Canny edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Apply Hough Line Transform to detect line-like structures (wrinkles)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, 
                               minLineLength=20, maxLineGap=10)
        
        if lines is not None:
            # Group nearby lines and analyze them
            line_groups = self._group_lines(lines)
            
            for group in line_groups:
                if len(group) >= 2:  # Multiple lines suggest a wrinkle
                    # Calculate average position and length
                    avg_x = np.mean([line[0] + line[2] for line in group]) // 2
                    avg_y = np.mean([line[1] + line[3] for line in group]) // 2
                    total_length = sum([np.sqrt((line[2]-line[0])**2 + (line[3]-line[1])**2) 
                                      for line in group])
                    
                    confidence = min(0.9, len(group) * 0.2 + total_length / 200)
                    
                    # Determine severity based on length and density
                    if total_length > 100 and len(group) > 4:
                        severity = SeverityLevel.SEVERE
                    elif total_length > 50 and len(group) > 2:
                        severity = SeverityLevel.MODERATE
                    else:
                        severity = SeverityLevel.MILD
                    
                    condition = SkinCondition(
                        condition_type="wrinkles",
                        confidence=confidence,
                        severity=severity,
                        location=(int(avg_x-10), int(avg_y-10), 20, 20),
                        description=f"Fine lines and wrinkles detected with {len(group)} line segments"
                    )
                    conditions.append(condition)
        
        return conditions
    
    def detect_pigmentation(self, face_region: np.ndarray) -> List[SkinCondition]:
        """
        Detect pigmentation issues like dark spots and uneven skin tone.
        
        Args:
            face_region: Cropped face region as numpy array
            
        Returns:
            List of detected pigmentation conditions
        """
        conditions = []
        
        # Convert to LAB color space for better luminance analysis
        lab = cv2.cvtColor(face_region, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]  # Luminance channel
        
        # Calculate mean luminance
        mean_luminance = np.mean(l_channel)
        
        # Create mask for dark spots (significantly darker than average)
        dark_threshold = mean_luminance - 20
        dark_mask = l_channel < dark_threshold
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dark_mask = cv2.morphologyEx(dark_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        
        # Find contours of dark spots
        contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if 20 < area < 1000:  # Filter by reasonable spot size
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate confidence based on contrast
                roi_luminance = np.mean(l_channel[y:y+h, x:x+w])
                contrast = (mean_luminance - roi_luminance) / mean_luminance
                confidence = min(0.9, contrast * 2)
                
                # Determine severity
                if contrast > 0.3:
                    severity = SeverityLevel.SEVERE
                elif contrast > 0.15:
                    severity = SeverityLevel.MODERATE
                else:
                    severity = SeverityLevel.MILD
                
                condition = SkinCondition(
                    condition_type="dark_spots",
                    confidence=confidence,
                    severity=severity,
                    location=(x, y, w, h),
                    description=f"Hyperpigmentation with {contrast:.1%} luminance difference"
                )
                conditions.append(condition)
        
        return conditions
    
    def _group_lines(self, lines: np.ndarray, distance_threshold: int = 20) -> List[List]:
        """
        Group nearby lines together to identify wrinkle patterns.
        
        Args:
            lines: Array of detected lines
            distance_threshold: Maximum distance between lines to group them
            
        Returns:
            List of line groups
        """
        if lines is None:
            return []
        
        groups = []
        used = set()
        
        for i, line1 in enumerate(lines):
            if i in used:
                continue
                
            group = [line1[0]]  # line1[0] contains [x1, y1, x2, y2]
            used.add(i)
            
            for j, line2 in enumerate(lines[i+1:], i+1):
                if j in used:
                    continue
                
                # Calculate distance between line centers
                center1 = ((line1[0][0] + line1[0][2]) / 2, (line1[0][1] + line1[0][3]) / 2)
                center2 = ((line2[0][0] + line2[0][2]) / 2, (line2[0][1] + line2[0][3]) / 2)
                distance = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
                
                if distance < distance_threshold:
                    group.append(line2[0])
                    used.add(j)
            
            groups.append(group)
        
        return groups
    
    def analyze_image(self, image_path: str) -> Dict:
        """
        Main method to analyze an image and detect all skin conditions.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Dictionary containing analysis results
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            
            # Detect face
            face_bbox = self.detect_face(image)
            if not face_bbox:
                return {
                    "status": "error",
                    "message": "No face detected in the image",
                    "conditions": []
                }
            
            # Extract face region
            x, y, w, h = face_bbox
            face_region = image[y:y+h, x:x+w]
            
            # Analyze different aspects
            all_conditions = []
            
            # Detect various skin conditions
            blemishes = self.detect_blemishes_and_acne(face_region)
            wrinkles = self.detect_wrinkles(face_region)
            pigmentation = self.detect_pigmentation(face_region)
            
            all_conditions.extend(blemishes)
            all_conditions.extend(wrinkles)
            all_conditions.extend(pigmentation)
            
            # Analyze overall texture
            texture_analysis = self.analyze_skin_texture(face_region)
            
            return {
                "status": "success",
                "face_detected": True,
                "face_region": face_bbox,
                "conditions": all_conditions,
                "texture_analysis": texture_analysis,
                "total_conditions": len(all_conditions)
            }
            
        except Exception as e:
            logger.error(f"Image analysis failed: {e}")
            return {
                "status": "error",
                "message": str(e),
                "conditions": []
            }
