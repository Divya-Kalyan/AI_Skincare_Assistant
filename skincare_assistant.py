"""
Main AI Skincare Assistant that coordinates all components for comprehensive
facial analysis, condition detection, recommendations, and progress tracking.
"""

from typing import Dict, List, Optional, Union
import json
import logging
from datetime import datetime
from pathlib import Path

from image_analyzer import FacialAnalyzer, SkinCondition
from condition_classifier import ConditionClassifier
from recommendations_engine import RecommendationsEngine, SkinType


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AISkincareAssistant:
    """
    Main AI Skincare Assistant that provides comprehensive facial analysis
    and personalized skincare recommendations.
    """
    
    def __init__(self, enable_progress_tracking: bool = True, 
                 progress_history_days: int = 365):
        """
        Initialize the AI Skincare Assistant.
        
        Args:
            enable_progress_tracking: Whether to track progress over time
            progress_history_days: Number of days to keep progress history
        """
        self.version = "1.0.0"
        self.analyzer = FacialAnalyzer()
        self.classifier = ConditionClassifier()
        self.recommendations_engine = RecommendationsEngine()
        
        logger.info(f"AI Skincare Assistant v{self.version} initialized")
    
    def analyze_skin(self, image_path: str, 
                    skin_type: Union[str, SkinType] = SkinType.NORMAL,
                    user_id: Optional[str] = None,
                    include_progress: bool = True) -> Dict:
        """
        Complete skin analysis pipeline with recommendations.
        
        Args:
            image_path: Path to the facial image
            skin_type: User's skin type (string or SkinType enum)
            user_id: Optional user identifier for personalization
            include_progress: Whether to include progress tracking analysis
            
        Returns:
            Complete structured JSON analysis results
        """
        try:
            # Validate inputs
            if not Path(image_path).exists():
                return self._create_error_response(f"Image file not found: {image_path}")
            
            # Convert skin type if string
            if isinstance(skin_type, str):
                try:
                    skin_type = SkinType(skin_type.lower())
                except ValueError:
                    return self._create_error_response(f"Invalid skin type: {skin_type}")
            
            # Step 1: Analyze the image
            logger.info(f"Starting facial analysis for image: {image_path}")
            analysis_results = self.analyzer.analyze_image(image_path)
            
            if analysis_results.get("status") == "error":
                return self._create_error_response(analysis_results.get("message", "Analysis failed"))
            
            # Step 2: Classify detected conditions
            conditions = analysis_results.get("conditions", [])
            classified_conditions = self.classifier.classify_multiple_conditions(conditions)
            condition_summary = self.classifier.get_condition_summary(conditions)
            
            # Step 3: Generate recommendations
            comprehensive_recommendations = self.recommendations_engine.generate_comprehensive_recommendations(
                analysis_results, skin_type
            )
            
            # Step 4: Progress tracking (if enabled and requested)
            progress_analysis = None
            session_id = None
            
            if self.enable_progress_tracking and include_progress:
                previous_session_id = self.progress_tracker.get_last_session_id()
                session_id = self.progress_tracker.add_analysis_result(analysis_results, image_path)
                
                # Try to get progress analysis (requires at least 2 sessions)
                try:
                    progress_analysis = self.progress_tracker.get_progress_analysis()
                except Exception as e:
                    logger.warning(f"Progress analysis failed: {e}")
                    progress_analysis = {
                        "status": "insufficient_data",
                        "message": "Need more analysis sessions for progress tracking"
                    }
            
            # Step 5: Compile comprehensive response
            response = self._create_comprehensive_response(
                analysis_results=analysis_results,
                classified_conditions=classified_conditions,
                condition_summary=condition_summary,
                recommendations=comprehensive_recommendations,
                progress_analysis=progress_analysis,
                skin_type=skin_type,
                user_id=user_id,
                session_id=session_id
            )
            
            logger.info(f"Analysis completed successfully. Session: {session_id}")
            return response
            
        except Exception as e:
            logger.error(f"Skin analysis failed: {e}")
            return self._create_error_response(f"Analysis failed: {str(e)}")
    
    def get_progress_summary(self, days_back: int = 30) -> Dict:
        """
        Get progress summary for the specified time period.
        
        Args:
            days_back: Number of days to analyze
            
        Returns:
            Progress analysis summary
        """
        if not self.enable_progress_tracking:
            return self._create_error_response("Progress tracking is disabled")
        
        try:
            return self.progress_tracker.get_progress_analysis(days_back)
        except Exception as e:
            logger.error(f"Progress summary failed: {e}")
            return self._create_error_response(f"Failed to generate progress summary: {str(e)}")
    
    def get_session_history(self, limit: int = 10) -> Dict:
        """
        Get recent analysis session history.
        
        Args:
            limit: Maximum number of sessions to return
            
        Returns:
            List of recent sessions
        """
        if not self.enable_progress_tracking:
            return self._create_error_response("Progress tracking is disabled")
        
        try:
            sessions = self.progress_tracker.get_session_history(limit)
            return {
                "status": "success",
                "sessions": sessions,
                "total_returned": len(sessions)
            }
        except Exception as e:
            logger.error(f"Session history retrieval failed: {e}")
            return self._create_error_response(f"Failed to get session history: {str(e)}")
    
    def export_progress_data(self) -> Dict:
        """
        Export progress tracking data for backup.
        
        Returns:
            Exported progress data
        """
        if not self.enable_progress_tracking:
            return self._create_error_response("Progress tracking is disabled")
        
        try:
            return self.progress_tracker.export_history()
        except Exception as e:
            logger.error(f"Progress data export failed: {e}")
            return self._create_error_response(f"Failed to export progress data: {str(e)}")
    
    def import_progress_data(self, progress_data: Dict) -> Dict:
        """
        Import progress tracking data from backup.
        
        Args:
            progress_data: Previously exported progress data
            
        Returns:
            Import status
        """
        if not self.enable_progress_tracking:
            return self._create_error_response("Progress tracking is disabled")
        
        try:
            self.progress_tracker.import_history(progress_data)
            return {
                "status": "success",
                "message": "Progress data imported successfully",
                "sessions_imported": len(progress_data.get("history", []))
            }
        except Exception as e:
            logger.error(f"Progress data import failed: {e}")
            return self._create_error_response(f"Failed to import progress data: {str(e)}")
    
    def get_ingredient_information(self, ingredient_name: str) -> Dict:
        """
        Get detailed information about a specific skincare ingredient.
        
        Args:
            ingredient_name: Name of the ingredient
            
        Returns:
            Ingredient information
        """
        try:
            # Access the private ingredient database
            ingredient_db = self.recommendations_engine.get_ingredient_database()
            
            # Find matching ingredient (case-insensitive)
            matching_key = None
            for key, info in ingredient_db.items():
                if (key.replace("_", " ").lower() == ingredient_name.lower() or 
                    info["name"].lower() == ingredient_name.lower()):
                    matching_key = key
                    break
            
            if not matching_key:
                return self._create_error_response(f"Ingredient '{ingredient_name}' not found in database")
            
            ingredient_info = ingredient_db[matching_key]
            return {
                "status": "success",
                "ingredient": {
                    "name": ingredient_info["name"],
                    "key": matching_key,
                    "recommended_concentration": ingredient_info["concentration"],
                    "target_conditions": ingredient_info["targets"],
                    "benefits": ingredient_info["benefits"],
                    "usage_notes": ingredient_info["usage_notes"],
                    "suitable_skin_types": [st.value for st in ingredient_info["skin_types"]]
                }
            }
        except Exception as e:
            logger.error(f"Ingredient information retrieval failed: {e}")
            return self._create_error_response(f"Failed to get ingredient information: {str(e)}")
    
    def _create_comprehensive_response(self, analysis_results: Dict,
                                     classified_conditions: List[Dict],
                                     condition_summary: Dict,
                                     recommendations: Dict,
                                     progress_analysis: Optional[Dict],
                                     skin_type: SkinType,
                                     user_id: Optional[str],
                                     session_id: Optional[str]) -> Dict:
        """Create the final comprehensive response structure."""
        
        # Convert SkinCondition objects to dictionaries for JSON serialization
        def serialize_condition(condition):
            from dataclasses import asdict
            condition_dict = asdict(condition)
                # Convert SeverityLevel enum to string
            if hasattr(condition_dict.get('severity'), 'value'):
                    condition_dict['severity'] = condition_dict['severity'].value
            return condition_dict
            return condition
        
        serialized_conditions = []
        for condition in analysis_results.get("conditions", []):
            serialized_conditions.append(serialize_condition(condition))
        
        response = {
            # Metadata
            "metadata": {
                "analysis_timestamp": datetime.now().isoformat(),
                "assistant_version": self.version,
                "session_id": session_id,
                "user_id": user_id,
                "skin_type": skin_type.value,
                "privacy_notice": "No images are stored. Only analysis results are retained for progress tracking."
            },
            
            # Core Analysis Results
            "facial_analysis": {
                "face_detected": analysis_results.get("face_detected", False),
                "face_region": analysis_results.get("face_region"),
                "total_conditions_detected": len(serialized_conditions),
                "texture_analysis": analysis_results.get("texture_analysis", {})
            },
            
            # Detected Conditions
            "detected_conditions": {
                "raw_detections": serialized_conditions,
                "classified_conditions": classified_conditions,
                "summary": condition_summary,
                "priority_conditions": condition_summary.get("primary_concerns", [])
            },
            
            # Personalized Recommendations
            "recommendations": recommendations,
            
            # Progress Tracking (if available)
            "progress_tracking": progress_analysis if progress_analysis else {
                "status": "not_available",
                "message": "Progress tracking requires multiple analysis sessions"
            },
            
            # Key Insights
            "key_insights": self._generate_key_insights(
                condition_summary, recommendations, progress_analysis
            ),
            
            # Quick Actions
            "quick_actions": self._generate_quick_actions(
                classified_conditions, recommendations
            ),
            
            # Overall Assessment
            "overall_assessment": {
                "skin_health_score": self._calculate_skin_health_score(condition_summary),
                "primary_focus": recommendations.get("analysis_summary", {}).get("recommended_focus", "maintenance"),
                "urgency_level": recommendations.get("product_recommendations", {}).get("priority_level", "maintenance_priority"),
                "consultation_recommended": self._should_recommend_consultation(condition_summary)
            }
        }
        
        return response
    
    def _generate_key_insights(self, condition_summary: Dict, 
                             recommendations: Dict,
                             progress_analysis: Optional[Dict]) -> List[str]:
        """Generate key insights from the analysis."""
        insights = []
        
        # Condition-based insights
        total_conditions = condition_summary.get("total_conditions", 0)
        if total_conditions == 0:
            insights.append("✨ No significant skin concerns detected - your skin looks healthy!")
        else:
            severity_dist = condition_summary.get("severity_distribution", {})
            severe_count = severity_dist.get("severe", 0)
            
            if severe_count > 0:
                insights.append(f"⚠️ {severe_count} severe condition(s) detected - consider professional consultation")
            else:
                insights.append(f"📊 {total_conditions} condition(s) detected - manageable with proper skincare routine")
        
        # Recommendation-based insights
        focus = recommendations.get("analysis_summary", {}).get("recommended_focus", "")
        if focus == "intensive_treatment":
            insights.append("🎯 Intensive treatment approach recommended for optimal results")
        elif focus == "targeted_treatment":
            insights.append("🎯 Targeted treatment needed for specific concerns")
        elif focus == "preventive_care":
            insights.append("🛡️ Preventive care approach will help maintain skin health")
        
        # Progress-based insights
        if progress_analysis and progress_analysis.get("status") != "insufficient_data":
            improvement_score = progress_analysis.get("improvement_score", {})
            score = improvement_score.get("score", 50)
            
            if score >= 70:
                insights.append("📈 Excellent progress - your routine is working well!")
            elif score >= 50:
                insights.append("📊 Moderate progress - stay consistent with your routine")
            else:
                insights.append("📉 Consider adjusting your routine for better results")
        
        return insights[:3]  # Limit to top 3 insights
    
    def _generate_quick_actions(self, classified_conditions: List[Dict],
                              recommendations: Dict) -> List[Dict]:
        """Generate quick action items based on analysis."""
        actions = []
        
        # High-priority conditions
        severe_conditions = [c for c in classified_conditions if c.get("severity") == "severe"]
        if severe_conditions:
            actions.append({
                "priority": "high",
                "action": "Address severe skin concerns",
                "description": f"Focus on treating {len(severe_conditions)} severe condition(s) first",
                "timeline": "immediate"
            })
        
        # Routine recommendations
        routine_focus = recommendations.get("product_recommendations", {}).get("routine", {}).get("routine_focus")
        if routine_focus:
            actions.append({
                "priority": "medium",
                "action": f"Implement {routine_focus.replace('_', ' ')} routine",
                "description": "Follow personalized morning and evening skincare routine",
                "timeline": "within 1 week"
            })
        
        # Sunscreen reminder
        actions.append({
            "priority": "high",
            "action": "Daily sunscreen application",
            "description": "Apply broad-spectrum SPF 30+ every morning, rain or shine",
            "timeline": "daily"
        })
        
        # Professional consultation
        if self._should_recommend_consultation({"severity_distribution": {"severe": len(severe_conditions)}}):
            actions.append({
                "priority": "high",
                "action": "Schedule dermatologist consultation",
                "description": "Professional evaluation recommended for severe conditions",
                "timeline": "within 2 weeks"
            })
        
        return actions[:min(4, len(actions))]
    
    def _calculate_skin_health_score(self, condition_summary: Dict) -> int:
        """Calculate overall skin health score (0-100)."""
        base_score = 100
        
        severity_dist = condition_summary.get("severity_distribution", {})
        severe_count = severity_dist.get("severe", 0)
        moderate_count = severity_dist.get("moderate", 0)
        mild_count = severity_dist.get("mild", 0)
        
        total = severe_count + moderate_count + mild_count
        if total > 0:
            deduction = (severe_count*20 + moderate_count*10 + mild_count*5)/total
            base_score -= deduction
        
        # Ensure score stays within 0-100 range
        return max(0, min(100, base_score))
    
    def _should_recommend_consultation(self, condition_summary: Dict) -> bool:
        """Determine if professional consultation should be recommended."""
        severity_dist = condition_summary.get("severity_distribution", {})
        severe_count = severity_dist.get("severe", 0)
        moderate_count = severity_dist.get("moderate", 0)
        
        return severe_count > 2 or (severe_count > 0 and moderate_count > 5)
    
    def _create_error_response(self, message: str) -> Dict:
        """Create standardized error response."""
        return {
            "status": "error",
            "error": {
                "message": message,
                "timestamp": datetime.now().isoformat(),
                "assistant_version": self.version
            },
            "suggestions": [
                "Ensure the image contains a clear, well-lit face",
                "Check that the image file exists and is readable",
                "Try with a different image if the problem persists",
                "Contact support if issues continue"
            ]
        }
    
    def get_system_info(self) -> Dict:
        """Get system information and capabilities."""
        return {
            "assistant_info": {
                "name": "AI Skincare Assistant",
                "version": self.version,
                "capabilities": [
                    "Facial detection and analysis",
                    "Skin condition detection (acne, wrinkles, dark spots, texture issues)",
                    "Severity assessment and classification",
                    "Personalized skincare recommendations",
                    "Progress tracking over time",
                    "Lifestyle and dietary suggestions",
                    "Product ingredient recommendations"
                ]
            },
            "detection_capabilities": {
                "supported_conditions": [
                    "Acne and blemishes",
                    "Wrinkles and fine lines", 
                    "Dark spots and hyperpigmentation",
                    "Texture irregularities",
                    "Skin roughness and unevenness"
                ],
                "severity_levels": ["mild", "moderate", "severe"],
                "confidence_scoring": True
            },
            "recommendation_features": {
                "skin_types_supported": [st.value for st in SkinType],
                "personalized_routines": True,
                "ingredient_recommendations": True,
                "lifestyle_advice": True,
                "progress_tracking": self.enable_progress_tracking
            },
            "privacy_features": {
                "image_storage": False,
                "data_retention": f"{self.progress_tracker.max_history_days if self.progress_tracker else 0} days",
                "user_data_protection": "Analysis results only, no personal images stored"
            }
        }

# Convenience function for quick analysis
def analyze_skin_quick(image_path: str, skin_type: str = "normal") -> Dict:
    """
    Quick skin analysis function for simple use cases.
    
    Args:
        image_path: Path to facial image
        skin_type: User's skin type
        
    Returns:
        Analysis results in JSON format
    """
    assistant = AISkincareAssistant()
    return assistant.analyze_skin(image_path, skin_type)
