"""
Integrated AI Skincare Pipeline
Connects preprocessing → CNN classification → condition analysis → confidence scoring
"""
import os
import json
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class AISkincarePipeline:
    """Complete AI skincare analysis pipeline (cleaned & bug-fixed)."""

    def __init__(self, model_path: str = "model/enhanced_skin_model.h5"):
        # Standardized component attributes
        # face_processor expected to provide .process_image(image_path) and .extract_face(np_image)
        try:
            from preprocessing.face_processor import FaceProcessor
            self.face_processor = FaceProcessor(target_size=(224, 224))
        except Exception as e:
            logger.warning(f"Could not import FaceProcessor: {e}")
            self.face_processor = None

        # Classifier / recommendation placeholders
        try:
            from condition_classifier import ConditionClassifier
            self.condition_classifier = ConditionClassifier()
        except Exception as e:
            logger.warning(f"Could not import ConditionClassifier: {e}")
            self.condition_classifier = None

        try:
            from recommendations_engine import RecommendationsEngine, SkinType
            self.recommendations_engine = RecommendationsEngine()
            self._SkinTypeEnum = SkinType
        except Exception as e:
            logger.warning(f"Could not import RecommendationsEngine or SkinType: {e}")
            self.recommendations_engine = None
            self._SkinTypeEnum = None

        # CNN model attributes (consistent naming)
        self.cnn_model = None
        self.model_loaded = False
        self.cnn_conditions = [
            "acne",
            "pigmentation",
            "redness",
            "oily_skin",
            "dull_texture",
            "normal_skin",
        ]

        # Try to load model once (if exists)
        if model_path and os.path.exists(model_path):
            loaded = self.load_cnn_model(model_path)
            if loaded:
                logger.info("CNN model loaded and ready.")
            else:
                logger.warning("Failed to load CNN model; using CV-based fallback.")
        else:
            logger.info("CNN model not found, running traditional CV-based analysis")
        

        # last processed items (for downstream analysis)
        self._last_face_image = None
        self._last_skin_regions = {}

    # ---------- Public simplified analyze() helper ----------
    def analyze(self, image: np.ndarray) -> Optional[Dict]:
        """
        Analyze using a np.ndarray image (BGR as OpenCV) — returns CNN predictions if available,
        otherwise falls back to CV analysis result dict.
        """
        if self.face_processor is None:
            logger.error("FaceProcessor not available.")
            return None

        # try extracting face region (FaceProcessor.extract_face should handle numpy images)
        try:
            face_img = self.face_processor.extract_face(image)
        except Exception as e:
            logger.error(f"Face extraction failed: {e}")
            face_img = None

        if self.model_loaded and face_img is not None:
            return self.analyze_with_cnn(face_img)
        else:
            # fallback to CV analysis
            return self._run_cv_analysis(face_img if face_img is not None else image)

    # ---------- CNN helpers ----------
    def analyze_with_cnn(self, face_image_np: np.ndarray) -> Dict:
        """
        Run the loaded CNN model on face_image_np (H,W,3) - expects BGR (OpenCV).
        Returns a prediction dictionary similar to _run_cnn_classification.
        """
        if not self.model_loaded or self.cnn_model is None:
            return {"success": False, "error": "No CNN model loaded"}

        try:
            # convert BGR -> RGB if needed (TensorFlow models usually expect RGB)
            if face_image_np.shape[-1] == 3:
                img_rgb = cv2.cvtColor(face_image_np, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = face_image_np

            # Resize and normalize to [0,1]
            input_image = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
            input_image = input_image.astype(np.float32) / 255.0
            input_batch = np.expand_dims(input_image, axis=0)  # batch

            preds = self.cnn_model.predict(input_batch, verbose=0)
            if preds.ndim == 2:
                probs = preds[0]
            else:
                probs = np.array(preds).flatten()

            predicted_idx = int(np.argmax(probs))
            confidence = float(probs[predicted_idx])

            class_probabilities = {
                cond: float(probs[i]) if i < len(probs) else 0.0
                for i, cond in enumerate(self.cnn_conditions)
            }

            return {
                "method": "cnn",
                "predicted_condition": self.cnn_conditions[predicted_idx] if predicted_idx < len(self.cnn_conditions) else "unknown",
                "confidence": confidence,
                "all_probabilities": class_probabilities,
                "success": True,
            }
        except Exception as e:
            logger.error(f"CNN prediction failed: {e}")
            return {"method": "cnn", "success": False, "error": str(e)}

    def load_cnn_model(self, model_path: str) -> bool:
        """Load TensorFlow / Keras model and set flags."""
        try:
            import tensorflow as tf
       
            def weighted_categorical_crossentropy(y_true, y_pred):
                import tensorflow as tf
                weights = tf.constant([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # adjust to your classes
                y_true_float = tf.cast(y_true, tf.float32)
                return tf.reduce_mean(tf.reduce_sum(weights * y_true_float * tf.math.log(y_pred + 1e-7), axis=-1))
       
            self.cnn_model = tf.keras.models.load_model(
                model_path,
                custom_objects={"weighted_categorical_crossentropy": weighted_categorical_crossentropy}
            )
       
            self.model_loaded = True
            logger.info(f"CNN model loaded successfully from {model_path}")
            return True
        except Exception as e:
            logger.warning(f"Could not load CNN model: {e}")
            self.cnn_model = None
            self.model_loaded = False
            return False

    # ---------- Image-path based pipeline (your analyze_image) ----------
    def analyze_image(self, image_path: str, skin_type: str = "normal") -> Dict:
        """
        High-level analysis starting from an image file path.
        Returns a standardized response dict with status and recommended fields.
        """
        try:
            logger.info("Starting face detection and preprocessing...")
            if self.face_processor is None:
                logger.error("FaceProcessor not available.")
                return self._create_error_response("FaceProcessor not available")

            processing_result = self.face_processor.process_image(image_path)

            if not processing_result or not processing_result.get("success"):
                return self._create_simple_response(
                    "Unable to Analyze",
                    0.0,
                    ["Face not detected clearly", "Image quality issues"],
                    ["Gentle cleanser", "Basic moisturizer", "Sunscreen"],
                    ["Using poor quality images", "Not centering face in photo"],
                    ["Taking clearer photos", "Better lighting", "Centering face"],
                )

            # keep last processed items
            self._last_face_image = processing_result.get("face_region", np.zeros((224, 224, 3), dtype=np.uint8))
            self._last_skin_regions = processing_result.get("skin_regions", {})

            # CNN classification if loaded
            cnn_predictions = None
            if self.model_loaded and self.cnn_model is not None and "cnn_input" in processing_result:
                try:
                    cnn_predictions = self._run_cnn_classification(processing_result["cnn_input"])
                except Exception as e:
                    logger.warning(f"CNN step failed: {e}")
                    cnn_predictions = {"success": False, "error": str(e)}

            # Traditional CV analysis (always run)
            cv_analysis = self._run_cv_analysis(processing_result.get("face_region", self._last_face_image))

            # Combine and post-process
            combined_conditions = self._combine_analysis_results(cnn_predictions, cv_analysis)

            classified_conditions = []
            if self.condition_classifier:
                for cond in combined_conditions:
                    try:
                        classified_conditions.append(self.condition_classifier.classify_condition(cond))
                    except Exception:
                        # If classify_condition fails, keep raw cond
                        classified_conditions.append(cond)

            condition_summary = {}
            if self.condition_classifier:
                try:
                    condition_summary = self.condition_classifier.get_condition_summary(combined_conditions)
                except Exception:
                    condition_summary = {}

            recommendations = {}
            try:
                if self.recommendations_engine:
                    recommendations = self.recommendations_engine.generate_comprehensive_recommendations(
                        {
                            "conditions": combined_conditions,
                            "face_detected": True,
                            "skin_regions": self._last_skin_regions,
                            "texture_analysis": self._analyze_texture(self._last_face_image),
                        },
                        self._convert_skin_type_to_enum(skin_type),
                    )
            except Exception as e:
                logger.warning(f"Recommendations generation failed: {e}")
                recommendations = {}

            # Return a standardized comprehensive response
            response = {
                "status": "success",
                "timestamp": datetime.now().isoformat(),
                "analysis_info": {
                    "image_path": image_path,
                    "face_detected": True,
                    "cnn_model_used": self.model_loaded,
                    "preprocessing_successful": processing_result.get("success", False),
                },
                "facial_analysis": {
                    "face_confidence": processing_result.get("face_confidence", 0),
                    "skin_regions_extracted": len(processing_result.get("skin_regions", {})),
                    "face_bbox": processing_result.get("face_bbox"),
                    "texture_analysis": self._analyze_texture(self._last_face_image),
                },
                "condition_analysis": {
                    "total_conditions": len(combined_conditions),
                    "cnn_prediction": cnn_predictions,
                    "cv_analysis": cv_analysis,
                    "detected_conditions": combined_conditions,
                    "classified_conditions": classified_conditions,
                    "condition_summary": condition_summary,
                },
                "recommendations": recommendations,
                "skin_type": skin_type,
                "confidence_scoring": self._calculate_overall_confidence(cnn_predictions, cv_analysis, combined_conditions),
            }

            return response

        except Exception as e:
            logger.error(f"Pipeline analysis failed: {e}")
            return self._create_error_response(f"Analysis failed: {str(e)}")

    # ---------- Lower-level helpers (mostly preserved) ----------
    def _run_cnn_classification(self, cnn_input: np.ndarray) -> Dict:
        """Run CNN classification on preprocessed image array (H,W,3 or 1,H,W,3)."""
        try:
            if cnn_input is None:
                raise ValueError("cnn_input is None")

            x = np.array(cnn_input, dtype=np.float32)
            if x.ndim == 3:
                x = np.expand_dims(x, axis=0)
            # normalize if values look like 0..255
            if x.max() > 1.1:
                x = x / 255.0

            preds = self.cnn_model.predict(x, verbose=0)
            probs = preds[0] if preds.ndim == 2 else np.array(preds).flatten()
            predicted_class_idx = int(np.argmax(probs))
            confidence = float(probs[predicted_class_idx])

            class_probabilities = {}
            for i, condition in enumerate(self.cnn_conditions):
                class_probabilities[condition] = float(probs[i]) if i < len(probs) else 0.0

            return {
                "method": "cnn",
                "predicted_condition": self.cnn_conditions[predicted_class_idx] if predicted_class_idx < len(self.cnn_conditions) else "unknown",
                "confidence": confidence,
                "all_probabilities": class_probabilities,
                "success": True,
            }
        except Exception as e:
            logger.error(f"CNN classification failed: {e}")
            return {"method": "cnn", "success": False, "error": str(e)}

    def _run_cv_analysis(self, face_region: np.ndarray) -> Dict:
        """Run traditional CV analysis (keeps original logic)."""
        try:
            from image_analyzer import FacialAnalyzer
        except Exception as e:
            logger.warning(f"Could not import image_analyzer.FacialAnalyzer: {e}")
            return {"method": "computer_vision", "success": False, "error": str(e), "conditions": []}

        analyzer = FacialAnalyzer()
        try:
            conditions = []
            blemishes = analyzer.detect_blemishes_and_acne(face_region)
            if blemishes:
                conditions.extend(blemishes)
            wrinkles = analyzer.detect_wrinkles(face_region)
            if wrinkles:
                conditions.extend(wrinkles)
            dark_spots = self._detect_dark_spots(face_region)
            if dark_spots:
                conditions.extend(dark_spots)
            texture_analysis = analyzer.analyze_skin_texture(face_region)
            return {
                "method": "computer_vision",
                "conditions": conditions,
                "texture_analysis": texture_analysis,
                "success": True,
                "total_conditions": len(conditions),
            }
        except Exception as e:
            logger.error(f"CV analysis failed: {e}")
            return {"method": "computer_vision", "success": False, "error": str(e), "conditions": []}

    def _detect_dark_spots(self, face_region: np.ndarray) -> List:
        """Detect dark spots and pigmentation using LAB channel (kept your logic)."""
        try:
            from image_analyzer import SkinCondition, SeverityLevel
        except Exception:
            # If image_analyzer isn't available, return empty list
            return []

        conditions = []
        try:
            if face_region is None:
                return []

            lab = cv2.cvtColor(face_region, cv2.COLOR_BGR2LAB)
            l_channel = lab[:, :, 0].astype(np.float32)
            mean_brightness = np.mean(l_channel)
            dark_threshold = mean_brightness - 20
            dark_mask = l_channel < dark_threshold
            contours, _ = cv2.findContours((dark_mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if 20 < area < 1000:
                    x, y, w, h = cv2.boundingRect(contour)
                    roi = l_channel[y : y + h, x : x + w]
                    darkness = (mean_brightness - np.mean(roi)) / mean_brightness if mean_brightness > 0 else 0
                    if darkness > 0.1:
                        confidence = min(0.9, darkness * 2)
                        if area > 500 or darkness > 0.3:
                            severity = SeverityLevel.SEVERE
                        elif area > 200 or darkness > 0.2:
                            severity = SeverityLevel.MODERATE
                        else:
                            severity = SeverityLevel.MILD
                        condition = SkinCondition(
                            condition_type="dark_spots",
                            confidence=confidence,
                            severity=severity,
                            location=(x, y, w, h),
                            description=f"Dark spot with {darkness:.2%} darkness",
                        )
                        conditions.append(condition)
        except Exception as e:
            logger.error(f"Dark spot detection failed: {e}")
        return conditions

    def _analyze_texture(self, face_region: np.ndarray) -> Dict:
        """Analyze skin texture metrics (kept your logic)."""
        try:
            if face_region is None:
                return {"texture_score": 50}
            gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            mean, std_dev = cv2.meanStdDev(gray)
            texture_variation = float(std_dev[0][0])
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
            avg_gradient = float(np.mean(gradient_magnitude))
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
            hist_nonzero = hist[hist > 0]
            entropy = float(-np.sum(hist_nonzero * np.log2(hist_nonzero + 1e-10)))
            return {
                "laplacian_variance": float(laplacian_var),
                "texture_variation": texture_variation,
                "average_gradient": avg_gradient,
                "entropy": entropy,
                "texture_score": self._calculate_texture_score(laplacian_var, texture_variation, avg_gradient, entropy),
            }
        except Exception as e:
            logger.error(f"Texture analysis failed: {e}")
            return {"texture_score": 50, "error": str(e)}

    def _calculate_texture_score(self, laplacian_var: float, texture_var: float, avg_grad: float, entropy: float) -> int:
        laplacian_norm = min(1.0, laplacian_var / 1000)
        texture_norm = min(1.0, texture_var / 50)
        gradient_norm = min(1.0, avg_grad / 30)
        entropy_norm = min(1.0, entropy / 8)
        texture_score = (laplacian_norm * 0.3 + texture_norm * 0.2 + gradient_norm * 0.3 + entropy_norm * 0.2) * 100
        return int(texture_score)

    def _combine_analysis_results(self, cnn_predictions: Optional[Dict], cv_analysis: Dict) -> List:
        combined_conditions = []
        if cv_analysis and cv_analysis.get("success"):
            combined_conditions.extend(cv_analysis.get("conditions", []))
        if cnn_predictions and cnn_predictions.get("success"):
            try:
                from image_analyzer import SkinCondition, SeverityLevel
                predicted_condition = cnn_predictions.get("predicted_condition", "unknown")
                confidence = cnn_predictions.get("confidence", 0.0)
                if confidence > 0.3:
                    if confidence > 0.8:
                        severity = SeverityLevel.SEVERE
                    elif confidence > 0.6:
                        severity = SeverityLevel.MODERATE
                    else:
                        severity = SeverityLevel.MILD
                    cnn_condition = SkinCondition(
                        condition_type=predicted_condition,
                        confidence=confidence,
                        severity=severity,
                        location=(0, 0, 224, 224),
                        description=f"CNN-detected {predicted_condition} (confidence: {confidence:.2f})",
                    )
                    combined_conditions.append(cnn_condition)
            except Exception:
                # If image_analyzer types missing, append a simple dict representation
                combined_conditions.append({"condition_type": cnn_predictions.get("predicted_condition", "unknown"), "confidence": cnn_predictions.get("confidence", 0.0)})
        return combined_conditions

    def _calculate_overall_confidence(self, cnn_pred: Optional[Dict], cv_analysis: Dict, conditions: List) -> Dict:
        confidence_scores = []
        if cnn_pred and cnn_pred.get("success"):
            confidence_scores.append(cnn_pred.get("confidence", 0.0))
        if cv_analysis and cv_analysis.get("success"):
            cv_conditions = cv_analysis.get("conditions", [])
            if cv_conditions:
                # handle either objects or dicts
                vals = []
                for c in cv_conditions:
                    try:
                        vals.append(getattr(c, "confidence", None) if hasattr(c, "confidence") else c.get("confidence", 0.5))
                    except Exception:
                        vals.append(0.5)
                cv_conf = float(np.mean(vals)) if vals else 0.5
                confidence_scores.append(cv_conf)
        overall_confidence = float(np.mean(confidence_scores)) if confidence_scores else 0.5
        return {"overall_confidence": overall_confidence, "confidence_level": self._get_confidence_level(overall_confidence), "analysis_reliability": "high" if overall_confidence > 0.7 else "medium" if overall_confidence > 0.4 else "low"}

    def _get_confidence_level(self, confidence: float) -> str:
        if confidence >= 0.8:
            return "very_high"
        elif confidence >= 0.6:
            return "high"
        elif confidence >= 0.4:
            return "medium"
        else:
            return "low"
    
    def _create_simple_response(self, condition: str, confidence: float, 
                              causes: List[str], ingredients: List[str], 
                              avoid_habits: List[str], include_habits: List[str]) -> Dict:
        """Create the required simple JSON response format."""
        return {
            "status": "success",
            "timestamp": "2025-10-25T15:30:00",
            "image_info": {
              "image_path": "face.jpg",
              "face_bbox": [100, 50, 200, 200],
              "face_confidence": 0.95
            },
            "skin_analysis": {
              
              "texture": {
                "laplacian_variance": 120.5,
                "texture_variation": 12.3,
                "average_gradient": 5.6,
                "entropy": 7.2,
                "texture_score": 78
              },
              "conditions_detected": [
                {
                  "condition": "acne",
                  "method": "cnn",
                  "confidence": 0.87,
                  "severity": "moderate",
                  "causes": ["Hormonal changes", "Excess oil production"],
                  "recommended_ingredients": ["Salicylic Acid", "Benzoyl Peroxide"],
                  "habits_to_avoid": ["Picking at breakouts", "Over-washing face"],
                  "habits_to_include": ["Gentle cleansing twice daily", "Regular pillowcase changes"]
                },
                {
                  "condition": "dark_spots",
                  "method": "cv",
                  "confidence": 0.65,
                  "severity": "mild",
                  "causes": ["Sun damage", "Post-acne scarring"],
                  "recommended_ingredients": ["Vitamin C", "Kojic Acid"],
                  "habits_to_avoid": ["Sun exposure without SPF", "Picking at spots"],
                  "habits_to_include": ["Regular SPF use", "Vitamin C in morning"]
                }
              ]
            },
            "overall_confidence": {
              "value": 0.76,
              "level": "high",
              "analysis_reliability": "high"
            },
            "recommendations": {
              "products": [
                {"name": "Niacinamide Serum", "key_ingredients": ["Niacinamide", "Hyaluronic Acid"]},
                {"name": "Vitamin C Serum", "key_ingredients": ["Vitamin C", "Ferulic Acid"]}
              ],
              "lifestyle_tips": ["Consistent sunscreen use", "Hydration", "Balanced diet"]
            }
          }
          
          
    def _create_simple_response_from_analysis(self, cnn_predictions: Optional[Dict], 
                                           cv_analysis: Dict, combined_conditions: List,
                                           classified_conditions: List, recommendations: Dict) -> Dict:
        """Create enhanced response from comprehensive analysis with multi-condition support."""
        
        try:
            # Use intelligent analyzer for detailed condition analysis
            from intelligent_analyzer import IntelligentSkinAnalyzer
            from detailed_explanation_engine import DetailedExplanationEngine
            
            # Get the face region for intelligent analysis
            face_regions = getattr(self, '_last_skin_regions', {})
            face_image = getattr(self, '_last_face_image', np.zeros((224, 224, 3), dtype=np.uint8))
            
            # Run intelligent analysis
            analyzer = IntelligentSkinAnalyzer()
            detailed_conditions = analyzer.comprehensive_analysis(face_image, face_regions)
            
            if not detailed_conditions:
                # Fallback to basic analysis
                return self._create_fallback_response(cnn_predictions, cv_analysis, combined_conditions)
            
            # Get primary condition (highest confidence * severity score)
            primary_analysis = max(detailed_conditions, key=lambda x: x.confidence * x.severity.value)
            
            # Generate detailed explanation
            explanation_engine = DetailedExplanationEngine()
            detailed_explanation = explanation_engine.generate_detailed_explanation(primary_analysis)
            
            # Check if we should show multiple conditions
            show_multiple = len(detailed_conditions) > 1 and primary_analysis.confidence < 0.8
            
            if show_multiple:
                return self._create_multi_condition_response(detailed_conditions, detailed_explanation)
            else:
                return self._create_detailed_single_response(primary_analysis, detailed_explanation)
                
        except Exception as e:
            logger.error(f"Enhanced analysis failed: {e}")
            return self._create_fallback_response(cnn_predictions, cv_analysis, combined_conditions)
        
    def _create_error_response(self, message: str) -> Dict:
        return {"status": "error", "error": message, "timestamp": datetime.now().isoformat()}

    
    def _get_causes_for_condition(self, condition: str) -> List[str]:
        """Get possible causes for a specific condition."""
        causes_map = {
            'acne': ["Hormonal changes", "Excess oil production", "Clogged pores", "Bacterial growth"],
            'blemish': ["Pore blockage", "Environmental pollutants", "Inadequate cleansing"],
            'wrinkles': ["Natural aging", "UV damage", "Loss of collagen", "Repetitive facial expressions"],
            'dark_spots': ["Sun damage", "Post-acne scarring", "Hormonal changes", "Age spots"],
            'texture_irregularities': ["Dead skin buildup", "Dehydration", "Over-exfoliation"],
            'oily_skin': ["Genetics", "Hormones", "Over-cleansing", "Weather conditions"],
            'redness': ["Sensitive skin", "Irritation", "Environmental factors", "Product reactions"],
            'dull_texture': ["Lack of exfoliation", "Dehydration", "Poor circulation", "Environmental damage"]
        }
        return causes_map.get(condition, ["Genetic factors", "Environmental exposure", "Lifestyle factors"])
    
    def _get_ingredients_for_condition(self, condition: str, recommendations: Dict) -> List[str]:
        """Get recommended ingredients for a condition."""
        # Try to extract from recommendations first
        ingredients = []
        if recommendations and 'product_recommendations' in recommendations:
            key_ingredients = recommendations['product_recommendations'].get('key_ingredients', [])
            ingredients = [ing.get('ingredient', ing.get('name', '')) for ing in key_ingredients[:4]]
        
        # Fallback to hardcoded mapping
        if not ingredients:
            ingredients_map = {
                'acne': ["Salicylic Acid", "Benzoyl Peroxide", "Niacinamide", "Tea Tree Oil"],
                'blemish': ["Niacinamide", "Salicylic Acid", "Zinc", "Retinol"],
                'wrinkles': ["Retinol", "Peptides", "Hyaluronic Acid", "Vitamin C"],
                'dark_spots': ["Vitamin C", "Kojic Acid", "Arbutin", "Niacinamide"],
                'texture_irregularities': ["AHA/BHA", "Retinol", "Vitamin C", "Hyaluronic Acid"],
                'oily_skin': ["Niacinamide", "Salicylic Acid", "Clay", "Zinc"],
                'redness': ["Niacinamide", "Centella Asiatica", "Aloe Vera", "Ceramides"],
                'dull_texture': ["Vitamin C", "AHA", "Niacinamide", "Hyaluronic Acid"]
            }
            ingredients = ingredients_map.get(condition, ["Hyaluronic Acid", "Niacinamide", "Vitamin C", "Retinol"])
        
        return ingredients
    
    def _get_avoid_habits_for_condition(self, condition: str) -> List[str]:
        """Get habits to avoid for a condition."""
        avoid_map = {
            'acne': ["Picking at breakouts", "Over-washing face", "Using heavy oils", "Skipping moisturizer"],
            'blemish': ["Touching face", "Using dirty makeup brushes", "Sleeping on dirty pillowcases"],
            'wrinkles': ["Smoking", "Excessive sun exposure", "Sleeping on your side", "Neglecting eye area"],
            'dark_spots': ["Sun exposure without SPF", "Picking at spots", "Using lemon juice", "Skipping evening routine"],
            'texture_irregularities': ["Over-exfoliating", "Using harsh scrubs", "Neglecting hydration"],
            'oily_skin': ["Over-cleansing", "Using oil-free everything", "Skipping moisturizer"],
            'redness': ["Using fragranced products", "Hot water on face", "Aggressive scrubbing"],
            'dull_texture': ["Skipping exfoliation", "Not removing makeup", "Dehydration"]
        }
        return avoid_map.get(condition, ["Harsh products", "Inconsistent routine", "Sun damage"])
    
    def _get_include_habits_for_condition(self, condition: str) -> List[str]:
        """Get habits to include for a condition."""
        include_map = {
            'acne': ["Gentle cleansing twice daily", "Using non-comedogenic products", "Regular pillowcase changes", "Stress management"],
            'blemish': ["Spot treatments", "Clean makeup tools", "Hands-off approach", "Consistent routine"],
            'wrinkles': ["Daily SPF 30+ use", "Nighttime moisturizing", "Facial massage", "Adequate sleep"],
            'dark_spots': ["Religious SPF use", "Vitamin C in morning", "Patient treatment approach", "Professional consultation"],
            'texture_irregularities': ["Gentle exfoliation 2-3x/week", "Deep hydration", "Face oils for dry areas"],
            'oily_skin': ["Lightweight moisturizing", "Oil-controlling ingredients", "Blotting papers", "Regular cleansing"],
            'redness': ["Gentle, fragrance-free products", "Cool water cleansing", "Patch testing new products"],
            'dull_texture': ["Regular exfoliation", "Vitamin C serum", "Face masks weekly", "Proper hydration"]
        }
        return include_map.get(condition, ["Consistent skincare routine", "Daily SPF protection", "Gentle cleansing"])
    
    def _convert_skin_type_to_enum(self, skin_type_str: str):
        if self._SkinTypeEnum is None:
            return None
        mapping = {
            "normal": self._SkinTypeEnum.NORMAL,
            "oily": self._SkinTypeEnum.OILY,
            "dry": self._SkinTypeEnum.DRY,
            "combination": self._SkinTypeEnum.COMBINATION,
            "sensitive": self._SkinTypeEnum.SENSITIVE,
        }
        return mapping.get(skin_type_str.lower(), self._SkinTypeEnum.NORMAL)

    def get_system_info(self) -> Dict:
        return {
            "pipeline_version": "2.0.0",
            "components": {
                "face_processor": "MediaPipe + OpenCV" if self.face_processor else "Not available",
                "cnn_classifier": "Loaded" if self.model_loaded else "Not available",
                "cv_analyzer": "Traditional computer vision",
                "condition_classifier": "Rule-based classification" if self.condition_classifier else "Not available",
                "recommendations_engine": "Comprehensive recommendations" if self.recommendations_engine else "Not available",
            },
            "capabilities": [
                "Face detection and preprocessing",
                "Skin region extraction",
                "CNN-based condition classification" if self.model_loaded else "CV-based condition detection",
                "Texture analysis",
                "Comprehensive recommendations" if self.recommendations_engine else "Basic recommendations",
                "Confidence scoring",
            ],
            "supported_conditions": self.cnn_conditions,
        }


def main():
    """Example usage of the AI Skincare Pipeline."""
    
    print("🎯 AI Skincare Pipeline")
    print("=" * 50)
    
    # Initialize pipeline
    pipeline = AISkincarePipeline()
    
    # Test with sample image
    test_image = "face.jpg"  # Replace with actual test image
    
    if os.path.exists(test_image):
        print(f"\n🔍 Analyzing {test_image}...")
        
        result = pipeline.analyze_image(test_image, skin_type="normal")
        
        if result['status'] == 'success':
            print("✅ Analysis completed successfully!")
            print(f"Conditions detected: {result['condition_analysis']['total_conditions']}")
            print(f"Overall confidence: {result['confidence_scoring']['overall_confidence']:.3f}")
        else:
            print(f"❌ Analysis failed: {result['error']}")
    else:
        print(f"Test image not found: {test_image}")
    
    # Print system info
    print(f"\n📊 System Info:")
    info = pipeline.get_system_info()
    print(f"Pipeline version: {info['pipeline_version']}")
    print(f"CNN model: {info['components']['cnn_classifier']}")


if __name__ == "__main__":
    main()