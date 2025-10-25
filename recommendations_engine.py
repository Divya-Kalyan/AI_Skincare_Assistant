"""
Comprehensive recommendations engine that provides personalized skincare advice,
product suggestions, and routine recommendations based on detected skin conditions.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import json

from image_analyzer import SkinCondition, SeverityLevel
from condition_classifier import ConditionClassifier, ConditionCategory

class SkinType(Enum):
    """Basic skin types for recommendation customization."""
    OILY = "oily"
    DRY = "dry"
    COMBINATION = "combination"
    SENSITIVE = "sensitive"
    NORMAL = "normal"

class TreatmentUrgency(Enum):
    """Priority levels for treatment recommendations."""
    IMMEDIATE = "immediate"
    SHORT_TERM = "short_term"
    MAINTENANCE = "maintenance"
    PREVENTIVE = "preventive"

@dataclass
class ProductRecommendation:
    """Structured product recommendation."""
    category: str
    product_type: str
    active_ingredients: List[str]
    application_method: str
    frequency: str
    notes: str
    urgency: TreatmentUrgency

@dataclass
class RoutineStep:
    """Individual step in a skincare routine."""
    step_number: int
    time_of_day: str  # morning, evening, both
    product_category: str
    instructions: str
    frequency: str

class RecommendationsEngine:
    """Engine for generating personalized skincare recommendations."""
    
    def __init__(self):
        """Initialize recommendations engine with knowledge bases."""
        self.classifier = ConditionClassifier()
        self._ingredient_database = self._build_ingredient_database()
        self._routine_templates = self._build_routine_templates()
        
    def _build_ingredient_database(self) -> Dict[str, Dict]:
        """Build database of active ingredients and their applications."""
        return {
            "salicylic_acid": {
                "name": "Salicylic Acid",
                "targets": ["acne", "blemish", "texture_irregularities"],
                "concentration": "0.5-2%",
                "benefits": [
                    "Exfoliates inside pores",
                    "Reduces inflammation",
                    "Prevents clogged pores"
                ],
                "usage_notes": "Start with lower concentration, use PM only",
                "skin_types": [SkinType.OILY, SkinType.COMBINATION]
            },
            
            "retinol": {
                "name": "Retinol",
                "targets": ["wrinkles", "texture_irregularities", "dark_spots"],
                "concentration": "0.25-1%",
                "benefits": [
                    "Stimulates collagen production",
                    "Accelerates cell turnover",
                    "Reduces fine lines",
                    "Improves skin texture"
                ],
                "usage_notes": "Start slowly, use PM only, always use sunscreen",
                "skin_types": [SkinType.NORMAL, SkinType.DRY, SkinType.COMBINATION]
            },
            
            "niacinamide": {
                "name": "Niacinamide",
                "targets": ["acne", "blemish", "dark_spots"],
                "concentration": "5-10%",
                "benefits": [
                    "Controls oil production",
                    "Reduces inflammation",
                    "Minimizes pores",
                    "Evens skin tone"
                ],
                "usage_notes": "Gentle for all skin types, can use AM/PM",
                "skin_types": list(SkinType)  # Suitable for all skin types
            },
            
            "vitamin_c": {
                "name": "Vitamin C",
                "targets": ["dark_spots", "texture_irregularities"],
                "concentration": "10-20%",
                "benefits": [
                    "Antioxidant protection",
                    "Brightens skin",
                    "Stimulates collagen",
                    "Fades dark spots"
                ],
                "usage_notes": "Use AM with sunscreen, may cause irritation initially",
                "skin_types": [SkinType.NORMAL, SkinType.DRY, SkinType.COMBINATION]
            },
            
            "hyaluronic_acid": {
                "name": "Hyaluronic Acid",
                "targets": ["wrinkles", "texture_irregularities"],
                "concentration": "1-2%",
                "benefits": [
                    "Intense hydration",
                    "Plumps skin",
                    "Reduces fine lines",
                    "Improves skin barrier"
                ],
                "usage_notes": "Apply to damp skin, suitable for all skin types",
                "skin_types": list(SkinType)
            },
            
            "benzoyl_peroxide": {
                "name": "Benzoyl Peroxide",
                "targets": ["acne", "blemish"],
                "concentration": "2.5-5%",
                "benefits": [
                    "Kills acne bacteria",
                    "Reduces inflammation",
                    "Prevents new breakouts"
                ],
                "usage_notes": "May cause dryness, start with lower concentration",
                "skin_types": [SkinType.OILY, SkinType.COMBINATION]
            }
        }
    
    def _build_routine_templates(self) -> Dict[str, Dict]:
        """Build skincare routine templates for different concerns."""
        return {
            "acne_focused": {
                "morning": [
                    RoutineStep(1, "morning", "cleanser", "Gentle gel cleanser with salicylic acid", "daily"),
                    RoutineStep(2, "morning", "treatment", "Niacinamide serum", "daily"),
                    RoutineStep(3, "morning", "moisturizer", "Oil-free moisturizer", "daily"),
                    RoutineStep(4, "morning", "sunscreen", "Broad-spectrum SPF 30+", "daily")
                ],
                "evening": [
                    RoutineStep(1, "evening", "cleanser", "Same gentle gel cleanser", "daily"),
                    RoutineStep(2, "evening", "treatment", "Salicylic acid or benzoyl peroxide", "alternate days"),
                    RoutineStep(3, "evening", "moisturizer", "Hydrating night moisturizer", "daily")
                ]
            },
            
            "anti_aging": {
                "morning": [
                    RoutineStep(1, "morning", "cleanser", "Gentle cream cleanser", "daily"),
                    RoutineStep(2, "morning", "treatment", "Vitamin C serum", "daily"),
                    RoutineStep(3, "morning", "moisturizer", "Hydrating moisturizer with hyaluronic acid", "daily"),
                    RoutineStep(4, "morning", "sunscreen", "Broad-spectrum SPF 30+", "daily")
                ],
                "evening": [
                    RoutineStep(1, "evening", "cleanser", "Same gentle cream cleanser", "daily"),
                    RoutineStep(2, "evening", "treatment", "Retinol serum", "3-4x per week"),
                    RoutineStep(3, "evening", "moisturizer", "Rich night cream", "daily")
                ]
            },
            
            "pigmentation_focused": {
                "morning": [
                    RoutineStep(1, "morning", "cleanser", "Gentle cleanser", "daily"),
                    RoutineStep(2, "morning", "treatment", "Vitamin C serum", "daily"),
                    RoutineStep(3, "morning", "moisturizer", "Hydrating moisturizer", "daily"),
                    RoutineStep(4, "morning", "sunscreen", "Broad-spectrum SPF 50+", "daily")
                ],
                "evening": [
                    RoutineStep(1, "evening", "cleanser", "Same gentle cleanser", "daily"),
                    RoutineStep(2, "evening", "treatment", "Retinol or alpha arbutin", "alternate nights"),
                    RoutineStep(3, "evening", "moisturizer", "Nourishing night moisturizer", "daily")
                ]
            }
        }
    
    def analyze_skin_concerns(self, conditions: List[SkinCondition], 
                            texture_analysis: Dict[str, float]) -> Dict:
        """
        Analyze skin concerns and determine primary focus areas.
        
        Args:
            conditions: List of detected skin conditions
            texture_analysis: Texture analysis results
            
        Returns:
            Analysis of primary skin concerns and focus areas
        """
        if not conditions:
            return {
                "primary_concerns": [],
                "secondary_concerns": [],
                "skin_assessment": "healthy",
                "recommended_focus": "maintenance"
            }
        
        # Categorize conditions by severity and type
        severe_conditions = [c for c in conditions if c.severity == SeverityLevel.SEVERE]
        moderate_conditions = [c for c in conditions if c.severity == SeverityLevel.MODERATE]
        
        # Determine primary concerns (severe conditions + most frequent moderate ones)
        concern_counts = {}
        for condition in conditions:
            concern_counts[condition.condition_type] = concern_counts.get(condition.condition_type, 0) + 1
        
        primary_concerns = []
        if severe_conditions:
            primary_concerns.extend([c.condition_type for c in severe_conditions])
        
        # Add most common moderate conditions
        sorted_concerns = sorted(concern_counts.items(), key=lambda x: x[1], reverse=True)
        for concern_type, count in sorted_concerns[:2]:
            if concern_type not in primary_concerns:
                primary_concerns.append(concern_type)
        
        # Assess texture issues
        texture_issues = []
        if texture_analysis.get('texture_roughness', 0) > 0.3:
            texture_issues.append("rough_texture")
        if texture_analysis.get('texture_variation', 0) > 0.4:
            texture_issues.append("uneven_texture")
        
        # Determine overall skin assessment
        if len(severe_conditions) > 2:
            skin_assessment = "problematic"
            recommended_focus = "intensive_treatment"
        elif len(severe_conditions) > 0 or len(moderate_conditions) > 3:
            skin_assessment = "concerning"
            recommended_focus = "targeted_treatment"
        elif len(moderate_conditions) > 0:
            skin_assessment = "manageable"
            recommended_focus = "preventive_care"
        else:
            skin_assessment = "healthy"
            recommended_focus = "maintenance"
        
        return {
            "primary_concerns": primary_concerns[:3],  # Limit to top 3
            "secondary_concerns": list(set([c.condition_type for c in conditions]) - set(primary_concerns)),
            "texture_issues": texture_issues,
            "skin_assessment": skin_assessment,
            "recommended_focus": recommended_focus,
            "severity_summary": {
                "severe_count": len(severe_conditions),
                "moderate_count": len(moderate_conditions),
                "mild_count": len([c for c in conditions if c.severity == SeverityLevel.MILD])
            }
        }
    
    def get_ingredient_recommendations(self, concerns: List[str], 
                                     skin_type: SkinType = SkinType.NORMAL) -> List[Dict]:
        """
        Get personalized ingredient recommendations based on skin concerns.
        
        Args:
            concerns: List of primary skin concerns
            skin_type: User's skin type
            
        Returns:
            List of recommended ingredients with usage instructions
        """
        recommended_ingredients = []
        
        for concern in concerns:
            for ingredient_key, ingredient_info in self._ingredient_database.items():
                if concern in ingredient_info["targets"] and skin_type in ingredient_info["skin_types"]:
                    recommendation = {
                        "ingredient": ingredient_info["name"],
                        "key": ingredient_key,
                        "target_concern": concern,
                        "concentration": ingredient_info["concentration"],
                        "benefits": ingredient_info["benefits"],
                        "usage_notes": ingredient_info["usage_notes"],
                        "suitable_for_skin_type": True
                    }
                    
                    # Avoid duplicates
                    if not any(r["key"] == ingredient_key for r in recommended_ingredients):
                        recommended_ingredients.append(recommendation)
        
        # Sort by number of concerns addressed
        def count_concerns_addressed(ingredient):
            return len([c for c in concerns if c in self._ingredient_database[ingredient["key"]]["targets"]])
        
        recommended_ingredients.sort(key=count_concerns_addressed, reverse=True)
        return recommended_ingredients[:5]  # Limit to top 5 recommendations
    
    def generate_routine_recommendations(self, concerns: List[str], 
                                       skin_type: SkinType = SkinType.NORMAL) -> Dict:
        """
        Generate personalized skincare routine recommendations.
        
        Args:
            concerns: List of primary skin concerns
            skin_type: User's skin type
            
        Returns:
            Structured routine recommendations
        """
        # Determine routine focus based on primary concerns
        routine_focus = "maintenance"
        
        if any(concern in ["acne", "blemish"] for concern in concerns):
            routine_focus = "acne_focused"
        elif any(concern in ["wrinkles", "fine_lines"] for concern in concerns):
            routine_focus = "anti_aging"
        elif any(concern in ["dark_spots", "pigmentation"] for concern in concerns):
            routine_focus = "pigmentation_focused"
        
        # Get base routine template
        base_routine = self._routine_templates.get(routine_focus, self._routine_templates.get("acne_focused", {}))
        
        # Customize routine based on skin type
        customized_routine = self._customize_routine_for_skin_type(base_routine, skin_type, concerns)
        
        return {
            "routine_focus": routine_focus,
            "skin_type_considered": skin_type.value,
            "morning_routine": customized_routine.get("morning", []),
            "evening_routine": customized_routine.get("evening", []),
            "weekly_additions": self._get_weekly_treatments(concerns, skin_type),
            "key_principles": self._get_key_principles(concerns, skin_type)
        }
    
    def _customize_routine_for_skin_type(self, base_routine: Dict, 
                                       skin_type: SkinType, concerns: List[str]) -> Dict:
        """Customize routine based on skin type."""
        customized = {}
        
        for time_period, steps in base_routine.items():
            customized_steps = []
            
            for step in steps:
                customized_step = {
                    "step": step.step_number,
                    "time": step.time_of_day,
                    "product_type": step.product_category,
                    "instructions": step.instructions,
                    "frequency": step.frequency
                }
                
                # Customize based on skin type
                if skin_type == SkinType.DRY:
                    if "cleanser" in step.product_category:
                        customized_step["instructions"] = customized_step["instructions"].replace("gel", "cream")
                    elif "moisturizer" in step.product_category:
                        customized_step["instructions"] += " (use richer formulation)"
                        
                elif skin_type == SkinType.OILY:
                    if "moisturizer" in step.product_category:
                        customized_step["instructions"] += " (lightweight, oil-free formula)"
                        
                elif skin_type == SkinType.SENSITIVE:
                    if "treatment" in step.product_category:
                        customized_step["instructions"] += " (start with lowest concentration)"
                        customized_step["frequency"] = "2-3x per week initially"
                
                customized_steps.append(customized_step)
            
            customized[time_period] = customized_steps
        
        return customized
    
    def _get_weekly_treatments(self, concerns: List[str], skin_type: SkinType) -> List[Dict]:
        """Get weekly treatment recommendations."""
        weekly_treatments = []
        
        if any(concern in ["texture_irregularities", "acne"] for concern in concerns):
            weekly_treatments.append({
                "treatment": "Chemical Exfoliant",
                "frequency": "1-2x per week",
                "instructions": "Use AHA/BHA treatment in the evening",
                "notes": "Start with once weekly, increase gradually"
            })
        
        if "wrinkles" in concerns:
            weekly_treatments.append({
                "treatment": "Hydrating Face Mask",
                "frequency": "1-2x per week",
                "instructions": "Apply hydrating mask after cleansing",
                "notes": "Focus on areas with fine lines"
            })
        
        if skin_type == SkinType.DRY:
            weekly_treatments.append({
                "treatment": "Overnight Hydrating Treatment",
                "frequency": "2-3x per week",
                "instructions": "Apply thicker treatment cream before bed",
                "notes": "Use on particularly dry areas"
            })
        
        return weekly_treatments
    
    def _get_key_principles(self, concerns: List[str], skin_type: SkinType) -> List[str]:
        """Get key skincare principles based on concerns and skin type."""
        principles = [
            "Always use broad-spectrum sunscreen during the day",
            "Introduce new products gradually",
            "Be consistent with your routine",
            "Listen to your skin and adjust as needed"
        ]
        
        if any(concern in ["acne", "blemish"] for concern in concerns):
            principles.extend([
                "Avoid over-cleansing or harsh scrubbing",
                "Don't skip moisturizer, even with oily skin",
                "Be patient - acne treatments take 6-12 weeks to show results"
            ])
        
        if "wrinkles" in concerns:
            principles.extend([
                "Prevention is easier than treatment",
                "Retinoids are gold standard for anti-aging",
                "Hydration is key for plump, youthful skin"
            ])
        
        if skin_type == SkinType.SENSITIVE:
            principles.extend([
                "Patch test new products",
                "Avoid products with strong fragrances",
                "Less is often more with sensitive skin"
            ])
        
        return principles
    
    def get_lifestyle_recommendations(self, concerns: List[str], 
                                    severity_distribution: Dict[str, int]) -> Dict:
        """
        Generate lifestyle recommendations based on skin concerns.
        
        Args:
            concerns: List of primary skin concerns
            severity_distribution: Distribution of condition severities
            
        Returns:
            Comprehensive lifestyle recommendations
        """
        recommendations = {
            "immediate_actions": [],
            "dietary_suggestions": [],
            "lifestyle_changes": [],
            "environmental_factors": [],
            "professional_consultation": False
        }
        
        # Immediate actions based on severity
        if severity_distribution.get("severe", 0) > 2:
            recommendations["immediate_actions"].extend([
                "Consider consulting a dermatologist",
                "Avoid picking or touching affected areas",
                "Simplify your skincare routine temporarily"
            ])
            recommendations["professional_consultation"] = True
        
        # Concern-specific recommendations
        if any(concern in ["acne", "blemish"] for concern in concerns):
            recommendations["dietary_suggestions"].extend([
                "Consider reducing dairy intake",
                "Limit high-glycemic foods",
                "Increase water intake",
                "Include omega-3 rich foods"
            ])
            
            recommendations["lifestyle_changes"].extend([
                "Change pillowcases frequently",
                "Clean phone screen regularly",
                "Avoid touching face throughout the day",
                "Manage stress through exercise or meditation"
            ])
        
        if "wrinkles" in concerns:
            recommendations["lifestyle_changes"].extend([
                "Sleep on your back when possible",
                "Use a humidifier in dry environments",
                "Quit smoking if applicable",
                "Stay hydrated (8+ glasses of water daily)"
            ])
            
            recommendations["environmental_factors"].extend([
                "Seek shade during peak sun hours (10am-4pm)",
                "Wear wide-brimmed hats outdoors",
                "Use sunglasses to prevent squinting",
                "Consider air purifier for bedroom"
            ])
        
        if "dark_spots" in concerns:
            recommendations["immediate_actions"].extend([
                "Never skip sunscreen, even indoors near windows",
                "Wear protective clothing when outdoors"
            ])
            
            recommendations["dietary_suggestions"].extend([
                "Increase antioxidant-rich foods (berries, green tea)",
                "Include vitamin C rich foods",
                "Consider vitamin E supplements (consult doctor first)"
            ])
        
        # General recommendations
        recommendations["lifestyle_changes"].extend([
            "Maintain consistent sleep schedule (7-9 hours)",
            "Exercise regularly to improve circulation",
            "Practice stress management techniques"
        ])
        
        recommendations["environmental_factors"].extend([
            "Use gentle, fragrance-free laundry detergent",
            "Maintain optimal humidity levels (40-60%) at home",
            "Protect skin from harsh weather conditions"
        ])
        
        return recommendations
    
    def generate_comprehensive_recommendations(self, analysis_results: Dict, 
                                             skin_type: SkinType = SkinType.NORMAL) -> Dict:
        """
        Generate comprehensive, personalized skincare recommendations.
        
        Args:
            analysis_results: Complete skin analysis results
            skin_type: User's skin type
            
        Returns:
            Complete recommendation package
        """
        conditions = analysis_results.get("conditions", [])
        texture_analysis = analysis_results.get("texture_analysis", {})
        
        # Analyze concerns
        concern_analysis = self.analyze_skin_concerns(conditions, texture_analysis)
        primary_concerns = concern_analysis["primary_concerns"]
        
        # Generate recommendations
        ingredient_recs = self.get_ingredient_recommendations(primary_concerns, skin_type)
        routine_recs = self.generate_routine_recommendations(primary_concerns, skin_type)
        
        # Get condition summary for severity assessment
        condition_summary = self.classifier.get_condition_summary(conditions)
        lifestyle_recs = self.get_lifestyle_recommendations(
            primary_concerns, 
            condition_summary.get("severity_distribution", {})
        )
        
        return {
            "analysis_summary": {
                "skin_assessment": concern_analysis["skin_assessment"],
                "primary_concerns": primary_concerns,
                "recommended_focus": concern_analysis["recommended_focus"],
                "total_conditions_detected": len(conditions)
            },
            
            "product_recommendations": {
                "key_ingredients": ingredient_recs,
                "routine": routine_recs,
                "priority_level": self._determine_priority_level(condition_summary)
            },
            
            "lifestyle_recommendations": lifestyle_recs,
            
            "timeline_expectations": {
                "immediate_improvements": "1-2 weeks (hydration, basic soothing)",
                "visible_changes": "4-6 weeks (most treatments)",
                "significant_results": "8-12 weeks (major improvements)",
                "maintenance_phase": "3-6 months (establish routine)"
            },
            
            "monitoring_advice": {
                "track_progress": "Take photos weekly in consistent lighting",
                "journal_reactions": "Note any product reactions or improvements",
                "adjustment_timeline": "Evaluate routine effectiveness after 6-8 weeks",
                "professional_check": "Consider dermatologist if no improvement after 3 months"
            }
        }
    
    def _determine_priority_level(self, condition_summary: Dict) -> str:
        """Determine priority level for treatment approach."""
        severe_count = condition_summary.get("severity_distribution", {}).get("severe", 0)
        moderate_count = condition_summary.get("severity_distribution", {}).get("moderate", 0)
        
        if severe_count > 2:
            return "high_priority"
        elif severe_count > 0 or moderate_count > 3:
            return "moderate_priority"
        else:
            return "maintenance_priority"
