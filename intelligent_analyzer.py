"""
Intelligent Condition Analysis System
Analyzes multiple visual features (texture, color, patterns) to provide 
accurate and varied skin condition predictions.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging
from scipy import ndimage
from sklearn.cluster import KMeans
from skimage import feature, measure, filters, segmentation
from skimage.feature import local_binary_pattern
import math

logger = logging.getLogger(__name__)

class ConditionSeverity(Enum):
    NONE = 0
    MILD = 1
    MODERATE = 2
    SEVERE = 3

@dataclass
class ConditionAnalysis:
    condition_type: str
    confidence: float
    severity: ConditionSeverity
    affected_area_percentage: float
    visual_features: Dict
    location_distribution: Dict
    recommendations_priority: str

class IntelligentSkinAnalyzer:
    """Intelligent analyzer that examines multiple visual features for accurate condition detection."""
    
    def __init__(self):
        self.condition_analyzers = {
            'acne': self._analyze_acne,
            'blemishes': self._analyze_blemishes,
            'wrinkles': self._analyze_wrinkles,
            'dark_spots': self._analyze_dark_spots,
            'texture_irregularities': self._analyze_texture,
            'oily_skin': self._analyze_oiliness,
            'dry_skin': self._analyze_dryness,
            'redness': self._analyze_redness,
            'pores': self._analyze_pores
        }
        
    def comprehensive_analysis(self, face_image: np.ndarray, skin_regions: Dict) -> List[ConditionAnalysis]:
        """
        Perform comprehensive analysis of all skin conditions.
        
        Args:
            face_image: Full face image
            skin_regions: Dictionary of extracted skin regions
            
        Returns:
            List of detected conditions with detailed analysis
        """
        detected_conditions = []
        
        # Analyze each condition type
        for condition_type, analyzer_func in self.condition_analyzers.items():
            try:
                analysis = analyzer_func(face_image, skin_regions)
                if analysis and analysis.confidence > 0.1:  # Only include meaningful detections
                    detected_conditions.append(analysis)
            except Exception as e:
                logger.warning(f"Analysis failed for {condition_type}: {e}")
                
        # Sort by confidence and severity
        detected_conditions.sort(key=lambda x: (x.confidence * x.severity.value), reverse=True)
        
        return detected_conditions
    
    def _analyze_acne(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze acne and active breakouts."""
        try:
            # Focus on T-zone and cheek areas
            analysis_regions = ['forehead', 'left_cheek', 'right_cheek', 'nose', 'chin']
            acne_features = []
            total_area = 0
            affected_area = 0
            
            for region_name in analysis_regions:
                if region_name not in skin_regions:
                    continue
                    
                region = skin_regions[region_name]
                if region.size == 0:
                    continue
                
                # Convert to different color spaces for better analysis
                hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
                lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
                
                # Detect red/inflamed areas (acne indicators)
                red_mask = self._detect_red_inflammation(hsv)
                
                # Detect raised bumps using gradient analysis
                bumps_mask = self._detect_raised_areas(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY))
                
                # Detect dark comedones (blackheads)
                comedones_mask = self._detect_comedones(lab)
                
                # Combine all acne indicators
                acne_mask = cv2.bitwise_or(red_mask, cv2.bitwise_or(bumps_mask, comedones_mask))
                
                # Calculate statistics
                region_area = region.shape[0] * region.shape[1]
                region_affected = np.sum(acne_mask > 0)
                
                total_area += region_area
                affected_area += region_affected
                
                # Analyze individual lesions
                contours, _ = cv2.findContours(acne_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if 5 < area < 500:  # Reasonable acne lesion size
                        # Analyze lesion characteristics
                        x, y, w, h = cv2.boundingRect(contour)
                        lesion_roi = region[y:y+h, x:x+w]
                        
                        # Calculate redness intensity
                        hsv_roi = hsv[y:y+h, x:x+w]
                        redness_score = self._calculate_redness_score(hsv_roi)
                        
                        # Calculate elevation (bump detection)
                        elevation_score = self._calculate_elevation_score(lesion_roi)
                        
                        acne_features.append({
                            'area': area,
                            'location': (x, y),
                            'region': region_name,
                            'redness': redness_score,
                            'elevation': elevation_score,
                            'lesion_type': self._classify_acne_lesion(redness_score, elevation_score)
                        })
            
            if not acne_features:
                return None
                
            # Calculate overall metrics
            affected_percentage = (affected_area / total_area) * 100 if total_area > 0 else 0
            
            # Determine severity based on count and affected area
            lesion_count = len(acne_features)
            if lesion_count > 20 or affected_percentage > 15:
                severity = ConditionSeverity.SEVERE
            elif lesion_count > 10 or affected_percentage > 8:
                severity = ConditionSeverity.MODERATE
            elif lesion_count > 3 or affected_percentage > 3:
                severity = ConditionSeverity.MILD
            else:
                severity = ConditionSeverity.NONE
            
            # Calculate confidence based on detection quality
            avg_redness = np.mean([f['redness'] for f in acne_features])
            avg_elevation = np.mean([f['elevation'] for f in acne_features])
            confidence = min(0.95, 0.3 + (avg_redness + avg_elevation) / 2)
            
            # Analyze location distribution
            location_dist = {}
            for feature in acne_features:
                region = feature['region']
                location_dist[region] = location_dist.get(region, 0) + 1
            
            return ConditionAnalysis(
                condition_type='acne',
                confidence=confidence,
                severity=severity,
                affected_area_percentage=affected_percentage,
                visual_features={
                    'lesion_count': lesion_count,
                    'average_redness': avg_redness,
                    'average_elevation': avg_elevation,
                    'lesion_types': [f['lesion_type'] for f in acne_features],
                    'largest_lesion_area': max([f['area'] for f in acne_features]) if acne_features else 0
                },
                location_distribution=location_dist,
                recommendations_priority='high' if severity.value >= 2 else 'medium'
            )
            
        except Exception as e:
            logger.error(f"Acne analysis failed: {e}")
            return None
    
    def _analyze_wrinkles(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze wrinkles and fine lines."""
        try:
            # Focus on areas prone to wrinkles
            analysis_regions = ['forehead', 'left_cheek', 'right_cheek']
            wrinkle_features = []
            total_area = 0
            affected_area = 0
            
            for region_name in analysis_regions:
                if region_name not in skin_regions:
                    continue
                    
                region = skin_regions[region_name]
                if region.size == 0:
                    continue
                
                gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                
                # Enhance contrast for better line detection
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                
                # Multi-scale line detection
                lines_mask = self._detect_lines_multiscale(enhanced)
                
                # Detect shadow patterns (wrinkle shadows)
                shadow_mask = self._detect_wrinkle_shadows(gray)
                
                # Combine line and shadow detection
                wrinkles_mask = cv2.bitwise_or(lines_mask, shadow_mask)
                
                # Morphological operations to connect line segments
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
                wrinkles_mask = cv2.morphologyEx(wrinkles_mask, cv2.MORPH_CLOSE, kernel)
                
                # Calculate statistics
                region_area = region.shape[0] * region.shape[1]
                region_affected = np.sum(wrinkles_mask > 0)
                
                total_area += region_area
                affected_area += region_affected
                
                # Analyze individual wrinkles
                contours, _ = cv2.findContours(wrinkles_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    # Filter by shape - wrinkles are typically elongated
                    area = cv2.contourArea(contour)
                    if area < 10:
                        continue
                        
                    # Calculate aspect ratio
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = max(w, h) / min(w, h)
                    
                    if aspect_ratio > 2:  # Elongated shape indicates wrinkle
                        # Calculate depth/prominence
                        wrinkle_roi = gray[y:y+h, x:x+w]
                        depth_score = self._calculate_wrinkle_depth(np.clip(wrinkle_roi.astype(np.int16), 0, 255).astype(np.uint8))

                        
                        wrinkle_features.append({
                            'area': area,
                            'length': max(w, h),
                            'location': (x, y),
                            'region': region_name,
                            'depth': depth_score,
                            'aspect_ratio': aspect_ratio
                        })
            
            if not wrinkle_features:
                return None
            
            # Calculate overall metrics
            affected_percentage = (affected_area / total_area) * 100 if total_area > 0 else 0
            wrinkle_count = len(wrinkle_features)
            avg_depth = np.mean([f['depth'] for f in wrinkle_features])
            max_length = max([f['length'] for f in wrinkle_features])
            
            # Determine severity
            if wrinkle_count > 15 or avg_depth > 0.8 or max_length > 50:
                severity = ConditionSeverity.SEVERE
            elif wrinkle_count > 8 or avg_depth > 0.6 or max_length > 30:
                severity = ConditionSeverity.MODERATE
            elif wrinkle_count > 3 or avg_depth > 0.4:
                severity = ConditionSeverity.MILD
            else:
                severity = ConditionSeverity.NONE
            
            confidence = min(0.9, 0.4 + avg_depth * 0.5)
            
            # Location distribution
            location_dist = {}
            for feature in wrinkle_features:
                region = feature['region']
                location_dist[region] = location_dist.get(region, 0) + 1
            
            return ConditionAnalysis(
                condition_type='wrinkles',
                confidence=confidence,
                severity=severity,
                affected_area_percentage=affected_percentage,
                visual_features={
                    'wrinkle_count': wrinkle_count,
                    'average_depth': avg_depth,
                    'maximum_length': max_length,
                    'total_length': sum([f['length'] for f in wrinkle_features]),
                    'density_score': wrinkle_count / (total_area / 1000) if total_area > 0 else 0
                },
                location_distribution=location_dist,
                recommendations_priority='high' if severity.value >= 3 else 'medium'
            )
            
        except Exception as e:
            logger.error(f"Wrinkle analysis failed: {e}")
            return None
    
    def _analyze_dark_spots(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze dark spots and hyperpigmentation."""
        try:
            spot_features = []
            total_area = 0
            affected_area = 0
            
            for region_name, region in skin_regions.items():
                if region.size == 0:
                    continue
                
                # Convert to LAB for better pigmentation analysis
                lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
                l_channel = lab[:, :, 0]
                a_channel = lab[:, :, 1]  # Green-Red axis
                b_channel = lab[:, :, 2]  # Blue-Yellow axis
                
                # Calculate adaptive threshold for this region
                mean_brightness = np.mean(l_channel)
                std_brightness = np.std(l_channel)
                
                # Detect significantly darker areas
                threshold = mean_brightness - 1.5 * std_brightness
                dark_mask = l_channel < threshold
                
                # Refine with color information to avoid shadows
                # Dark spots typically have different color characteristics than shadows
                color_variance = np.var(a_channel) + np.var(b_channel)
                
                # Apply morphological operations to clean up the mask
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                dark_mask = cv2.morphologyEx(dark_mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
                dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
                
                # Calculate statistics
                region_area = region.shape[0] * region.shape[1]
                region_affected = np.sum(dark_mask > 0)
                
                total_area += region_area
                affected_area += region_affected
                
                # Analyze individual spots
                contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if 10 < area < 1000:  # Reasonable spot size
                        x, y, w, h = cv2.boundingRect(contour)
                        spot_roi = l_channel[y:y+h, x:x+w]
                        
                        # Calculate darkness intensity
                        spot_darkness = (mean_brightness - np.mean(spot_roi)) / mean_brightness
                        
                        # Calculate uniformity (spots are typically uniform)
                        uniformity = 1.0 - (np.std(spot_roi) / np.mean(spot_roi)) if np.mean(spot_roi) > 0 else 0
                        
                        # Calculate circularity (spots are often round)
                        perimeter = cv2.arcLength(contour, True)
                        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                        
                        spot_features.append({
                            'area': area,
                            'location': (x, y),
                            'region': region_name,
                            'darkness': spot_darkness,
                            'uniformity': uniformity,
                            'circularity': circularity,
                            'spot_type': self._classify_dark_spot(area, darkness=spot_darkness, uniformity=uniformity)
                        })
            
            if not spot_features:
                return None
            
            # Calculate overall metrics
            affected_percentage = (affected_area / total_area) * 100 if total_area > 0 else 0
            spot_count = len(spot_features)
            avg_darkness = np.mean([f['darkness'] for f in spot_features])
            
            # Determine severity
            if spot_count > 25 or affected_percentage > 20 or avg_darkness > 0.4:
                severity = ConditionSeverity.SEVERE
            elif spot_count > 15 or affected_percentage > 12 or avg_darkness > 0.3:
                severity = ConditionSeverity.MODERATE
            elif spot_count > 5 or affected_percentage > 5 or avg_darkness > 0.2:
                severity = ConditionSeverity.MILD
            else:
                severity = ConditionSeverity.NONE
            
            confidence = min(0.9, 0.3 + avg_darkness * 1.5)
            
            # Location distribution
            location_dist = {}
            for feature in spot_features:
                region = feature['region']
                location_dist[region] = location_dist.get(region, 0) + 1
            
            return ConditionAnalysis(
                condition_type='dark_spots',
                confidence=confidence,
                severity=severity,
                affected_area_percentage=affected_percentage,
                visual_features={
                    'spot_count': spot_count,
                    'average_darkness': avg_darkness,
                    'largest_spot_area': max([f['area'] for f in spot_features]) if spot_features else 0,
                    'spot_types': [f['spot_type'] for f in spot_features],
                    'clustering_score': self._calculate_spot_clustering(spot_features)
                },
                location_distribution=location_dist,
                recommendations_priority='high' if severity.value >= 2 else 'medium'
            )
            
        except Exception as e:
            logger.error(f"Dark spots analysis failed: {e}")
            return None
    
    def _analyze_texture(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze skin texture irregularities."""
        try:
            texture_scores = []
            total_area = 0
            
            for region_name, region in skin_regions.items():
                if region.size == 0:
                    continue
                    
                gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                
                # Multiple texture analysis methods
                # 1. Local Binary Pattern for texture uniformity
                lbp = local_binary_pattern(gray, 8, 1, method='uniform')
                lbp_variance = np.var(lbp)
                
                # 2. Gradient magnitude for surface roughness
                grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
                roughness_score = np.mean(gradient_magnitude)
                
                # 3. Entropy for texture randomness
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
                hist = hist.flatten()
                hist = hist[hist > 0]
                entropy = -np.sum(hist * np.log2(hist)) if len(hist) > 0 else 0
                
                # 4. Standard deviation for uniformity
                texture_uniformity = 1.0 / (1.0 + np.std(gray))
                
                # 5. Contrast analysis
                contrast = np.max(gray) - np.min(gray)
                
                region_area = region.shape[0] * region.shape[1]
                total_area += region_area
                
                texture_scores.append({
                    'region': region_name,
                    'lbp_variance': lbp_variance,
                    'roughness': roughness_score,
                    'entropy': entropy,
                    'uniformity': texture_uniformity,
                    'contrast': contrast,
                    'area': region_area
                })
            
            if not texture_scores:
                return None
            
            # Calculate weighted averages
            total_weight = sum([score['area'] for score in texture_scores])
            weighted_roughness = sum([score['roughness'] * score['area'] for score in texture_scores]) / total_weight
            weighted_uniformity = sum([score['uniformity'] * score['area'] for score in texture_scores]) / total_weight
            weighted_entropy = sum([score['entropy'] * score['area'] for score in texture_scores]) / total_weight
            
            # Overall texture quality score (0-1, where 0 is perfect, 1 is very irregular)
            texture_irregularity = (
                (weighted_roughness / 50.0) * 0.4 +  # Normalize roughness
                (1.0 - weighted_uniformity) * 0.3 +   # Inverted uniformity
                (weighted_entropy / 8.0) * 0.3        # Normalize entropy
            )
            
            texture_irregularity = min(1.0, texture_irregularity)
            
            # Determine severity based on irregularity score
            if texture_irregularity > 0.7:
                severity = ConditionSeverity.SEVERE
            elif texture_irregularity > 0.5:
                severity = ConditionSeverity.MODERATE
            elif texture_irregularity > 0.3:
                severity = ConditionSeverity.MILD
            else:
                severity = ConditionSeverity.NONE
            
            confidence = min(0.85, 0.2 + texture_irregularity * 0.8)
            affected_percentage = texture_irregularity * 100
            
            # Location analysis
            location_dist = {}
            for score in texture_scores:
                region = score['region']
                region_irregularity = (score['roughness'] / 50.0 + (1.0 - score['uniformity'])) / 2
                location_dist[region] = region_irregularity
            
            return ConditionAnalysis(
                condition_type='texture_irregularities',
                confidence=confidence,
                severity=severity,
                affected_area_percentage=affected_percentage,
                visual_features={
                    'roughness_score': weighted_roughness,
                    'uniformity_score': weighted_uniformity,
                    'entropy_score': weighted_entropy,
                    'overall_irregularity': texture_irregularity,
                    'most_affected_region': max(location_dist.items(), key=lambda x: x[1])[0] if location_dist else None
                },
                location_distribution=location_dist,
                recommendations_priority='medium' if severity.value >= 2 else 'low'
            )
            
        except Exception as e:
            logger.error(f"Texture analysis failed: {e}")
            return None
    
    # Helper methods for specific detection algorithms
    
    def _detect_red_inflammation(self, hsv_image: np.ndarray) -> np.ndarray:
        """Detect red/inflamed areas in HSV image."""
        # Define red color ranges in HSV
        lower_red1 = np.array([0, 70, 50])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 70, 50])
        upper_red2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hsv_image, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv_image, lower_red2, upper_red2)
        return cv2.bitwise_or(mask1, mask2)
    
    def _detect_raised_areas(self, gray_image: np.ndarray) -> np.ndarray:
        """Detect raised areas using gradient analysis."""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
        
        # Calculate gradients
        grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        
        # Calculate gradient magnitude
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Threshold to find areas with high gradients (edges of raised areas)
        threshold = np.percentile(gradient_magnitude, 85)
        raised_mask = (gradient_magnitude > threshold).astype(np.uint8) * 255
        
        # Apply morphological closing to fill in raised areas
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        raised_mask = cv2.morphologyEx(raised_mask, cv2.MORPH_CLOSE, kernel)
        
        return raised_mask
    
    def _detect_comedones(self, lab_image: np.ndarray) -> np.ndarray:
        """Detect dark comedones (blackheads) in LAB image."""
        l_channel = lab_image[:, :, 0]
        
        # Find very dark spots
        threshold = np.percentile(l_channel, 10)  # Bottom 10% of brightness
        dark_mask = (l_channel < threshold).astype(np.uint8) * 255
        
        # Apply morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)
        
        return dark_mask
    
    def _calculate_redness_score(self, hsv_roi: np.ndarray) -> float:
        """Calculate redness intensity in HSV ROI."""
        if hsv_roi.size == 0:
            return 0.0
        
        # Focus on saturation and value for redness assessment
        saturation = hsv_roi[:, :, 1]
        value = hsv_roi[:, :, 2]
        
        # High saturation + reasonable brightness = red inflammation
        red_score = np.mean(saturation) / 255.0 * np.mean(value) / 255.0
        return min(1.0, red_score * 2)  # Amplify the score
    
    def _calculate_elevation_score(self, roi: np.ndarray) -> float:
        """Calculate elevation/bump score for a region."""
        if roi.size == 0:
            return 0.0
        
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Calculate gradient magnitude
        grad_x = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Higher gradient = more elevated
        elevation_score = np.mean(gradient_magnitude) / 100.0  # Normalize
        return min(1.0, elevation_score)
    
    def _classify_acne_lesion(self, redness: float, elevation: float) -> str:
        """Classify type of acne lesion based on characteristics."""
        if elevation > 0.6:
            if redness > 0.5:
                return "papule"  # Red bump
            else:
                return "whitehead"  # White bump
        elif redness > 0.4:
            return "macule"  # Red spot
        else:
            return "comedone"  # Blackhead/whitehead
    
    def _detect_lines_multiscale(self, gray_image: np.ndarray) -> np.ndarray:
        """Detect lines at multiple scales for wrinkle detection with improved thresholds and clipping."""
        gray_image = gray_image.astype(np.int16)
        lines_mask = np.zeros_like(gray_image, dtype=np.uint8)
        
        for kernel_size in [3, 5, 7]:
            kernel_h = np.ones((1, kernel_size), np.float32)
            kernel_h[0, kernel_size // 2] = -2 * kernel_size
            kernel_v = np.ones((kernel_size, 1), np.float32)
            kernel_v[kernel_size // 2, 0] = -2 * kernel_size
        
            h_lines = cv2.filter2D(gray_image, cv2.CV_32F, kernel_h)
            v_lines = cv2.filter2D(gray_image, cv2.CV_32F, kernel_v)
        
            combined = np.abs(h_lines) + np.abs(v_lines)
            combined = np.clip(combined, 0, 255)
        
            # Lower threshold percentile to detect more faint lines
            threshold = np.percentile(combined, 80)
            scale_mask = (combined > threshold).astype(np.uint8) * 255
            lines_mask = cv2.bitwise_or(lines_mask, scale_mask)
        
        return lines_mask
        
        
    
    def _detect_wrinkle_shadows(self, gray_image: np.ndarray) -> np.ndarray:
        gray_image = gray_image.astype(np.int16)
        blurred = cv2.GaussianBlur(gray_image, (3, 3), 0)
        
        kernel_xx = np.array([[1, -2, 1]], dtype=np.float32)
        kernel_yy = np.array([[1], [-2], [1]], dtype=np.float32)
        d2_dx2 = cv2.filter2D(blurred, cv2.CV_32F, kernel_xx)
        d2_dy2 = cv2.filter2D(blurred, cv2.CV_32F, kernel_yy)
        
        curvature = np.abs(d2_dx2) + np.abs(d2_dy2)
        curvature = np.clip(curvature, 0, 255)
        
        # Lower threshold percentile for more sensitivity
        threshold = np.percentile(curvature, 75)
        shadow_mask = (curvature > threshold).astype(np.uint8) * 255
        return shadow_mask
        

    
    def _calculate_wrinkle_depth(self, wrinkle_roi: np.ndarray) -> float:
        """Calculate depth/prominence of wrinkle."""
        if wrinkle_roi.size == 0:
            return 0.0
        
        # Calculate brightness variation
        brightness_range = np.max(wrinkle_roi) - np.min(wrinkle_roi)
        depth_score = brightness_range / 255.0
        
        return min(1.0, depth_score)
    
    def _classify_dark_spot(self, area: float, darkness: float, uniformity: float) -> str:
        """Classify type of dark spot."""
        if area > 300:
            return "large_pigmentation"
        elif darkness > 0.4:
            if uniformity > 0.7:
                return "age_spot"
            else:
                return "post_inflammatory_hyperpigmentation"
        else:
            return "small_pigmentation"
    
    def _calculate_spot_clustering(self, spot_features: List[Dict]) -> float:
        """Calculate how clustered the spots are."""
        if len(spot_features) < 3:
            return 0.0
        
        # Extract locations
        locations = np.array([[f['location'][0], f['location'][1]] for f in spot_features])
        
        # Calculate pairwise distances
        distances = []
        for i in range(len(locations)):
            for j in range(i + 1, len(locations)):
                dist = np.linalg.norm(locations[i] - locations[j])
                distances.append(dist)
        
        # Lower average distance = more clustered
        avg_distance = np.mean(distances)
        clustering_score = max(0.0, 1.0 - avg_distance / 100.0)  # Normalize
        
        return clustering_score
    
    # Placeholder methods for additional analyses
    def _analyze_blemishes(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze general blemishes (simplified version of acne analysis)."""
        # Similar to acne analysis but less specific
        return None
    
    def _analyze_oiliness(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze skin oiliness based on shine and texture."""
        # Would analyze reflectance patterns and skin texture
        return None
    
    def _analyze_dryness(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze skin dryness based on texture and flaking."""
        # Would analyze texture patterns and surface irregularities
        return None
    
    def _analyze_redness(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze general redness and sensitivity."""
        # Would analyze color patterns and inflammation
        return None
    
    def _analyze_pores(self, face_image: np.ndarray, skin_regions: Dict) -> Optional[ConditionAnalysis]:
        """Analyze pore visibility and size."""
        # Would analyze circular dark areas and their distribution
        return None


def main():
    """Example usage of the intelligent analyzer."""
    analyzer = IntelligentSkinAnalyzer()
    
    print("Intelligent Skin Analyzer initialized")
    print(f"Supported conditions: {list(analyzer.condition_analyzers.keys())}")
    print("\nFeatures:")
    print("- Multi-feature visual analysis")
    print("- Severity assessment")
    print("- Location distribution tracking")
    print("- Confidence scoring")
    print("- Detailed condition characterization")
    

if __name__ == "__main__":
    main()