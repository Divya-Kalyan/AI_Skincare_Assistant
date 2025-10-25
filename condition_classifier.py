"""
Condition classification system for organizing and categorizing detected skin conditions.
Provides detailed classification, severity assessment, and condition-specific information.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from enum import Enum
import json

from image_analyzer import SkinCondition, SeverityLevel

class ConditionCategory(Enum):
    """Categories for different types of skin conditions."""
    INFLAMMATORY = "inflammatory"
    PIGMENTATION = "pigmentation"
    AGING = "aging"
    TEXTURE = "texture"
    STRUCTURAL = "structural"

@dataclass
class ConditionInfo:
    """Detailed information about a specific skin condition type."""
    name: str
    category: ConditionCategory
    description: str
    common_causes: List[str]
    typical_locations: List[str]
    prevention_tips: List[str]
    
class ConditionClassifier:
    """Classifies and provides detailed information about detected skin conditions."""
    
    def __init__(self):
        """Initialize the classifier with condition knowledge base."""
        self._condition_database = self._build_condition_database()
        
    def _build_condition_database(self) -> Dict[str, ConditionInfo]:
        """Build comprehensive database of skin condition information."""
        return {
            "acne": ConditionInfo(
                name="Acne",
                category=ConditionCategory.INFLAMMATORY,
                description="Inflammatory lesions caused by clogged pores and bacterial infection",
                common_causes=[
                    "Hormonal changes",
                    "Excess sebum production",
                    "Bacterial infection (P. acnes)",
                    "Clogged hair follicles",
                    "Genetics",
                    "Stress",
                    "Certain cosmetic products"
                ],
                typical_locations=[
                    "T-zone (forehead, nose, chin)",
                    "Cheeks",
                    "Jawline",
                    "Temples"
                ],
                prevention_tips=[
                    "Maintain consistent cleansing routine",
                    "Use non-comedogenic products",
                    "Avoid touching face frequently",
                    "Change pillowcases regularly",
                    "Manage stress levels",
                    "Stay hydrated"
                ]
            ),
            
            "blemish": ConditionInfo(
                name="Blemish",
                category=ConditionCategory.INFLAMMATORY,
                description="Small inflammatory spots or imperfections on the skin",
                common_causes=[
                    "Minor pore blockage",
                    "Bacterial buildup",
                    "Skin irritation",
                    "Environmental pollutants",
                    "Inadequate cleansing"
                ],
                typical_locations=[
                    "Any area of the face",
                    "Most common on oily areas"
                ],
                prevention_tips=[
                    "Regular gentle cleansing",
                    "Use spot treatments",
                    "Avoid picking or squeezing",
                    "Maintain clean environment",
                    "Use antibacterial products sparingly"
                ]
            ),
            
            "wrinkles": ConditionInfo(
                name="Wrinkles",
                category=ConditionCategory.AGING,
                description="Fine lines and creases caused by aging and loss of skin elasticity",
                common_causes=[
                    "Natural aging process",
                    "UV radiation exposure",
                    "Repetitive facial expressions",
                    "Loss of collagen and elastin",
                    "Dehydration",
                    "Smoking",
                    "Poor skincare habits"
                ],
                typical_locations=[
                    "Around eyes (crow's feet)",
                    "Forehead",
                    "Between eyebrows (frown lines)",
                    "Around mouth",
                    "Nasolabial folds"
                ],
                prevention_tips=[
                    "Daily sunscreen use (SPF 30+)",
                    "Moisturize regularly",
                    "Use retinoids",
                    "Stay hydrated",
                    "Avoid smoking",
                    "Facial exercises",
                    "Sleep on your back"
                ]
            ),
            
            "dark_spots": ConditionInfo(
                name="Dark Spots",
                category=ConditionCategory.PIGMENTATION,
                description="Hyperpigmented areas caused by excess melanin production",
                common_causes=[
                    "Sun damage (solar lentigines)",
                    "Post-inflammatory hyperpigmentation",
                    "Hormonal changes (melasma)",
                    "Age-related changes",
                    "Acne scarring",
                    "Skin trauma"
                ],
                typical_locations=[
                    "Cheeks",
                    "Forehead",
                    "Upper lip",
                    "Bridge of nose",
                    "Temples"
                ],
                prevention_tips=[
                    "Consistent sunscreen use",
                    "Wear protective clothing",
                    "Avoid peak sun hours",
                    "Don't pick at acne",
                    "Use vitamin C serum",
                    "Consider professional treatments"
                ]
            ),
            
            "texture_irregularities": ConditionInfo(
                name="Texture Irregularities",
                category=ConditionCategory.TEXTURE,
                description="Uneven skin surface with rough or bumpy texture",
                common_causes=[
                    "Buildup of dead skin cells",
                    "Clogged pores",
                    "Dehydration",
                    "Over-exfoliation",
                    "Environmental damage",
                    "Aging",
                    "Genetics"
                ],
                typical_locations=[
                    "Cheeks",
                    "Forehead",
                    "Chin",
                    "Around nose"
                ],
                prevention_tips=[
                    "Regular but gentle exfoliation",
                    "Maintain skin hydration",
                    "Use appropriate moisturizer",
                    "Avoid harsh scrubbing",
                    "Use chemical exfoliants (AHA/BHA)",
                    "Protect from environmental damage"
                ]
            )
        }
    
    def classify_condition(self, condition: SkinCondition) -> Dict:
        """
        Classify a detected condition and provide detailed information.
        
        Args:
            condition: Detected skin condition
            
        Returns:
            Dictionary with detailed classification and information
        """
        condition_info = self._condition_database.get(condition.condition_type)
        
        if not condition_info:
            # Fallback for unknown conditions
            condition_info = ConditionInfo(
                name=condition.condition_type.replace("_", " ").title(),
                category=ConditionCategory.STRUCTURAL,
                description="Detected skin concern requiring attention",
                common_causes=["Various factors"],
                typical_locations=["Face"],
                prevention_tips=["Maintain good skincare routine"]
            )
        
        return {
            "condition_id": f"{condition.condition_type}_{hash(str(condition.location))}",
            "type": condition.condition_type,
            "name": condition_info.name,
            "category": condition_info.category.value,
            "confidence": round(condition.confidence, 3),
            "severity": condition.severity.value,
            "location": {
                "x": condition.location[0],
                "y": condition.location[1],
                "width": condition.location[2],
                "height": condition.location[3]
            },
            "description": condition.description,
            "detailed_info": {
                "category_description": condition_info.description,
                "common_causes": condition_info.common_causes,
                "typical_locations": condition_info.typical_locations,
                "prevention_tips": condition_info.prevention_tips
            }
        }
    
    def classify_multiple_conditions(self, conditions: List[SkinCondition]) -> List[Dict]:
        """
        Classify multiple conditions and return structured results.
        
        Args:
            conditions: List of detected skin conditions
            
        Returns:
            List of classified conditions with detailed information
        """
        return [self.classify_condition(condition) for condition in conditions]
    
    def get_severity_distribution(self, conditions: List[SkinCondition]) -> Dict[str, int]:
        """
        Get distribution of severity levels across all conditions.
        
        Args:
            conditions: List of detected conditions
            
        Returns:
            Dictionary with severity counts
        """
        distribution = {"mild": 0, "moderate": 0, "severe": 0}
        
        for condition in conditions:
            distribution[condition.severity.value] += 1
            
        return distribution
    
    def get_category_distribution(self, conditions: List[SkinCondition]) -> Dict[str, int]:
        """
        Get distribution of condition categories.
        
        Args:
            conditions: List of detected conditions
            
        Returns:
            Dictionary with category counts
        """
        distribution = {}
        
        for condition in conditions:
            condition_info = self._condition_database.get(condition.condition_type)
            if condition_info:
                category = condition_info.category.value
                distribution[category] = distribution.get(category, 0) + 1
        
        return distribution
    
    def get_priority_conditions(self, conditions: List[SkinCondition]) -> List[Dict]:
        """
        Get conditions sorted by priority (severity and confidence).
        
        Args:
            conditions: List of detected conditions
            
        Returns:
            List of conditions sorted by priority
        """
        # Define severity weights
        severity_weights = {
            SeverityLevel.SEVERE: 3,
            SeverityLevel.MODERATE: 2,
            SeverityLevel.MILD: 1
        }
        
        # Calculate priority score for each condition
        priority_conditions = []
        for condition in conditions:
            priority_score = (
                severity_weights[condition.severity] * 0.7 + 
                condition.confidence * 0.3
            )
            
            classified = self.classify_condition(condition)
            classified["priority_score"] = round(priority_score, 3)
            priority_conditions.append(classified)
        
        # Sort by priority score (highest first)
        return sorted(priority_conditions, key=lambda x: x["priority_score"], reverse=True)
    
    def get_condition_summary(self, conditions: List[SkinCondition]) -> Dict:
        """
        Get comprehensive summary of all detected conditions.
        
        Args:
            conditions: List of detected conditions
            
        Returns:
            Comprehensive summary dictionary
        """
        if not conditions:
            return {
                "total_conditions": 0,
                "severity_distribution": {"mild": 0, "moderate": 0, "severe": 0},
                "category_distribution": {},
                "primary_concerns": [],
                "overall_assessment": "No significant skin concerns detected"
            }
        
        severity_dist = self.get_severity_distribution(conditions)
        category_dist = self.get_category_distribution(conditions)
        priority_conditions = self.get_priority_conditions(conditions)
        
        # Determine overall assessment
        severe_count = severity_dist["severe"]
        moderate_count = severity_dist["moderate"]
        
        if severe_count > 3:
            overall_assessment = "Multiple severe concerns detected - professional consultation recommended"
        elif severe_count > 0 or moderate_count > 5:
            overall_assessment = "Several concerns detected - focused skincare routine recommended"
        elif moderate_count > 0:
            overall_assessment = "Minor to moderate concerns - consistent skincare maintenance needed"
        else:
            overall_assessment = "Minimal concerns detected - continue current skincare routine"
        
        return {
            "total_conditions": len(conditions),
            "severity_distribution": severity_dist,
            "category_distribution": category_dist,
            "primary_concerns": priority_conditions[:3],  # Top 3 priority conditions
            "overall_assessment": overall_assessment,
            "confidence_range": {
                "min": round(min(c.confidence for c in conditions), 3),
                "max": round(max(c.confidence for c in conditions), 3),
                "average": round(sum(c.confidence for c in conditions) / len(conditions), 3)
            }
        }
