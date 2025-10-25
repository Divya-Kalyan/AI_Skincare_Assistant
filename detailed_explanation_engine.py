"""
Detailed Explanation Engine
Provides comprehensive, personalized explanations for skin conditions
with specific causes, treatments, and lifestyle recommendations.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import json
from intelligent_analyzer import ConditionAnalysis, ConditionSeverity

@dataclass
class DetailedExplanation:
    """Comprehensive explanation for a skin condition."""
    condition_name: str
    user_friendly_description: str
    severity_explanation: str
    detailed_causes: List[Dict[str, str]]  # cause, explanation, likelihood
    recommended_ingredients: List[Dict[str, str]]  # ingredient, purpose, usage, concentration
    habits_to_avoid: List[Dict[str, str]]  # habit, reason, impact_level
    habits_to_include: List[Dict[str, str]]  # habit, benefit, implementation, frequency
    treatment_timeline: Dict[str, str]
    when_to_see_dermatologist: List[str]
    lifestyle_factors: Dict[str, List[str]]
    prevention_strategies: List[str]
    confidence_explanation: str

class DetailedExplanationEngine:
    """Engine that provides comprehensive, personalized skincare explanations."""
    
    def __init__(self):
        self.condition_database = self._build_comprehensive_database()
        self.ingredient_library = self._build_ingredient_library()
        self.lifestyle_factors = self._build_lifestyle_factors()
        
    def _build_comprehensive_database(self) -> Dict:
        """Build comprehensive database of skin conditions with detailed explanations."""
        return {
            'acne': {
                'user_friendly_name': 'Acne-Prone Skin',
                'description': 'Active breakouts caused by clogged pores, bacterial growth, and inflammation',
                'severity_descriptions': {
                    ConditionSeverity.MILD: 'Few scattered comedones and occasional papules',
                    ConditionSeverity.MODERATE: 'Multiple inflammatory lesions across several areas',
                    ConditionSeverity.SEVERE: 'Widespread inflammatory acne with potential scarring'
                },
                'detailed_causes': [
                    {
                        'cause': 'Hormonal fluctuations',
                        'explanation': 'Increased androgen production stimulates sebaceous glands to produce excess oil',
                        'likelihood': 'Very Common',
                        'age_groups': ['teens', 'young_adults', 'women_hormonal_changes']
                    },
                    {
                        'cause': 'Bacterial overgrowth',
                        'explanation': 'Propionibacterium acnes bacteria multiply in clogged pores, causing inflammation',
                        'likelihood': 'Common',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Genetic predisposition',
                        'explanation': 'Family history of acne increases likelihood due to inherited pore structure and oil production',
                        'likelihood': 'Common',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Stress-related factors',
                        'explanation': 'Chronic stress increases cortisol production, which can worsen acne inflammation',
                        'likelihood': 'Moderate',
                        'age_groups': ['adults']
                    },
                    {
                        'cause': 'Dietary triggers',
                        'explanation': 'High-glycemic foods and dairy products may exacerbate acne in susceptible individuals',
                        'likelihood': 'Moderate',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Improper skincare routine',
                        'explanation': 'Over-cleansing, harsh products, or comedogenic ingredients can worsen breakouts',
                        'likelihood': 'Common',
                        'age_groups': ['all']
                    }
                ],
                'timeline_expectations': {
                    'immediate': '1-2 weeks - Reduced inflammation with proper treatment',
                    'short_term': '4-6 weeks - Noticeable improvement in active breakouts',
                    'long_term': '12-16 weeks - Significant clearing with consistent routine',
                    'maintenance': '6+ months - Ongoing management to prevent recurrence'
                },
                'dermatologist_consultation': [
                    'Cystic or nodular acne lesions present',
                    'Scarring or post-inflammatory hyperpigmentation developing',
                    'No improvement after 8-12 weeks of consistent treatment',
                    'Acne severely impacting quality of life or self-esteem',
                    'Multiple areas affected (face, chest, back)'
                ],
                'prevention_strategies': [
                    'Maintain consistent, gentle skincare routine',
                    'Avoid touching or picking at breakouts',
                    'Use non-comedogenic makeup and skincare products',
                    'Change pillowcases and wash makeup brushes regularly',
                    'Manage stress through relaxation techniques',
                    'Consider dietary modifications if triggers are identified'
                ]
            },
            
            'wrinkles': {
                'user_friendly_name': 'Signs of Aging (Wrinkles & Fine Lines)',
                'description': 'Visible lines and creases caused by decreased collagen production and repeated muscle movements',
                'severity_descriptions': {
                    ConditionSeverity.MILD: 'Fine lines visible mainly when making expressions',
                    ConditionSeverity.MODERATE: 'Noticeable lines at rest, particularly around eyes and mouth',
                    ConditionSeverity.SEVERE: 'Deep wrinkles and folds affecting multiple facial areas'
                },
                'detailed_causes': [
                    {
                        'cause': 'Natural aging process',
                        'explanation': 'Collagen and elastin production decreases by 1% annually after age 25',
                        'likelihood': 'Universal',
                        'age_groups': ['adults_25+']
                    },
                    {
                        'cause': 'Sun damage (photoaging)',
                        'explanation': 'UV radiation breaks down collagen fibers and elastin, accelerating aging',
                        'likelihood': 'Very Common',
                        'age_groups': ['all_with_sun_exposure']
                    },
                    {
                        'cause': 'Repetitive facial expressions',
                        'explanation': 'Muscle contractions create grooves that become permanent as skin loses elasticity',
                        'likelihood': 'Common',
                        'age_groups': ['adults_30+']
                    },
                    {
                        'cause': 'Smoking and environmental toxins',
                        'explanation': 'Free radicals damage collagen and reduce blood flow to skin',
                        'likelihood': 'Common',
                        'age_groups': ['smokers', 'urban_dwellers']
                    },
                    {
                        'cause': 'Dehydration and poor nutrition',
                        'explanation': 'Inadequate hydration and nutrients compromise skin barrier function',
                        'likelihood': 'Moderate',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Sleep position',
                        'explanation': 'Sleeping on side or stomach can create compression wrinkles over time',
                        'likelihood': 'Moderate',
                        'age_groups': ['adults_40+']
                    }
                ],
                'timeline_expectations': {
                    'immediate': '2-4 weeks - Improved hydration and skin texture',
                    'short_term': '8-12 weeks - Smoother appearance with consistent treatment',
                    'long_term': '6-12 months - Visible improvement in fine lines',
                    'maintenance': 'Ongoing - Prevention of further aging with consistent care'
                },
                'dermatologist_consultation': [
                    'Deep wrinkles that significantly impact appearance',
                    'Rapid development of new lines and wrinkles',
                    'Interest in professional treatments (Botox, fillers, laser)',
                    'Asymmetrical aging or unusual wrinkle patterns',
                    'Skin texture changes beyond normal aging'
                ],
                'prevention_strategies': [
                    'Daily broad-spectrum SPF 30+ sunscreen application',
                    'Wear sunglasses and wide-brimmed hats outdoors',
                    'Use retinoids for collagen stimulation',
                    'Maintain consistent hydration routine',
                    'Practice facial relaxation techniques',
                    'Sleep on back when possible',
                    'Avoid smoking and limit alcohol consumption'
                ]
            },
            
            'dark_spots': {
                'user_friendly_name': 'Hyperpigmentation & Dark Spots',
                'description': 'Areas of increased melanin production resulting in darker skin patches',
                'severity_descriptions': {
                    ConditionSeverity.MILD: 'Few small spots with minimal contrast',
                    ConditionSeverity.MODERATE: 'Multiple noticeable spots affecting appearance',
                    ConditionSeverity.SEVERE: 'Extensive pigmentation significantly altering skin tone'
                },
                'detailed_causes': [
                    {
                        'cause': 'Post-inflammatory hyperpigmentation',
                        'explanation': 'Dark marks left behind after acne, cuts, or other skin injuries heal',
                        'likelihood': 'Very Common',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Sun damage (solar lentigines)',
                        'explanation': 'UV exposure triggers excess melanin production in localized areas',
                        'likelihood': 'Very Common',
                        'age_groups': ['adults_30+']
                    },
                    {
                        'cause': 'Melasma (hormonal pigmentation)',
                        'explanation': 'Hormone fluctuations during pregnancy or contraceptive use trigger pigmentation',
                        'likelihood': 'Common',
                        'age_groups': ['pregnant_women', 'women_on_hormones']
                    },
                    {
                        'cause': 'Age-related changes',
                        'explanation': 'Cumulative sun damage and decreased skin renewal create age spots',
                        'likelihood': 'Common',
                        'age_groups': ['adults_50+']
                    },
                    {
                        'cause': 'Medication-induced pigmentation',
                        'explanation': 'Certain medications can increase photosensitivity leading to dark spots',
                        'likelihood': 'Less Common',
                        'age_groups': ['medication_users']
                    },
                    {
                        'cause': 'Genetic predisposition',
                        'explanation': 'Some individuals are naturally more prone to developing hyperpigmentation',
                        'likelihood': 'Moderate',
                        'age_groups': ['all']
                    }
                ],
                'timeline_expectations': {
                    'immediate': '4-6 weeks - Prevention of new dark spots with consistent SPF',
                    'short_term': '8-12 weeks - Lightening of surface pigmentation begins',
                    'long_term': '6-12 months - Significant improvement in established spots',
                    'maintenance': 'Ongoing - Consistent sun protection prevents recurrence'
                },
                'dermatologist_consultation': [
                    'Rapidly changing or irregular spots',
                    'Very dark or raised pigmented lesions',
                    'Spots that bleed, itch, or change texture',
                    'Extensive pigmentation affecting large areas',
                    'No improvement after 4-6 months of treatment',
                    'Desire for professional treatments (laser, chemical peels)'
                ],
                'prevention_strategies': [
                    'Religious daily SPF 30+ application and reapplication',
                    'Avoid peak sun hours (10 AM - 4 PM)',
                    'Wear protective clothing and seek shade',
                    'Treat acne promptly to prevent post-inflammatory marks',
                    'Avoid picking at skin or popping pimples',
                    'Use antioxidant serums for additional protection'
                ]
            },
            
            'texture_irregularities': {
                'user_friendly_name': 'Uneven Skin Texture',
                'description': 'Rough, bumpy, or uneven skin surface due to various factors affecting skin renewal',
                'severity_descriptions': {
                    ConditionSeverity.MILD: 'Slightly rough texture noticeable to touch',
                    ConditionSeverity.MODERATE: 'Visible texture irregularities affecting skin appearance',
                    ConditionSeverity.SEVERE: 'Significantly rough texture with visible bumps and uneven surface'
                },
                'detailed_causes': [
                    {
                        'cause': 'Dead skin cell buildup',
                        'explanation': 'Inadequate exfoliation allows dead cells to accumulate on skin surface',
                        'likelihood': 'Very Common',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Clogged pores and comedones',
                        'explanation': 'Blocked follicles create bumpy texture and uneven skin surface',
                        'likelihood': 'Common',
                        'age_groups': ['teens', 'young_adults']
                    },
                    {
                        'cause': 'Dehydration',
                        'explanation': 'Insufficient skin moisture leads to flakiness and rough texture',
                        'likelihood': 'Common',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Environmental damage',
                        'explanation': 'Pollution, harsh weather, and UV exposure compromise skin barrier',
                        'likelihood': 'Common',
                        'age_groups': ['all']
                    },
                    {
                        'cause': 'Over-exfoliation',
                        'explanation': 'Excessive scrubbing or chemical exfoliation can damage skin barrier',
                        'likelihood': 'Moderate',
                        'age_groups': ['skincare_enthusiasts']
                    },
                    {
                        'cause': 'Keratosis pilaris',
                        'explanation': 'Genetic condition causing keratin buildup around hair follicles',
                        'likelihood': 'Moderate',
                        'age_groups': ['genetic_predisposition']
                    }
                ],
                'timeline_expectations': {
                    'immediate': '1-2 weeks - Smoother feel with proper hydration',
                    'short_term': '4-8 weeks - Noticeable improvement in texture',
                    'long_term': '3-6 months - Significant smoothing with consistent care',
                    'maintenance': 'Ongoing - Regular exfoliation maintains smooth texture'
                },
                'dermatologist_consultation': [
                    'Persistent rough patches that don\'t improve',
                    'Texture changes accompanied by itching or irritation',
                    'Rapidly worsening texture irregularities',
                    'Suspected underlying skin conditions',
                    'Desire for professional treatments (microdermabrasion, chemical peels)'
                ],
                'prevention_strategies': [
                    'Establish regular but gentle exfoliation routine',
                    'Maintain adequate skin hydration',
                    'Protect skin from environmental damage',
                    'Avoid harsh scrubbing or over-exfoliation',
                    'Use appropriate moisturizers for skin type',
                    'Consider humidifier in dry climates'
                ]
            }
        }
    
    def _build_ingredient_library(self) -> Dict:
        """Build comprehensive ingredient library with detailed information."""
        return {
            'salicylic_acid': {
                'name': 'Salicylic Acid (BHA)',
                'purpose': 'Exfoliates inside pores and reduces inflammation',
                'concentration': '0.5-2%',
                'usage': 'Apply in evening, start 2-3 times per week',
                'benefits': 'Unclogs pores, reduces blackheads, calms inflammation',
                'precautions': 'May cause initial dryness, use sunscreen',
                'suitable_for': ['acne', 'texture_irregularities', 'oily_skin'],
                'avoid_if': ['very_sensitive_skin', 'pregnancy_caution']
            },
            
            'retinol': {
                'name': 'Retinol (Vitamin A)',
                'purpose': 'Stimulates collagen production and accelerates cell turnover',
                'concentration': '0.25-1%',
                'usage': 'Apply at night, start once weekly and gradually increase',
                'benefits': 'Reduces fine lines, improves texture, fades dark spots',
                'precautions': 'Mandatory sunscreen use, may cause initial irritation',
                'suitable_for': ['wrinkles', 'texture_irregularities', 'dark_spots'],
                'avoid_if': ['pregnancy', 'breastfeeding', 'very_sensitive_skin']
            },
            
            'niacinamide': {
                'name': 'Niacinamide (Vitamin B3)',
                'purpose': 'Regulates oil production and strengthens skin barrier',
                'concentration': '5-10%',
                'usage': 'Apply morning or evening, suitable for daily use',
                'benefits': 'Controls oil, minimizes pores, reduces inflammation, fades spots',
                'precautions': 'Very well tolerated, minimal side effects',
                'suitable_for': ['acne', 'oily_skin', 'dark_spots', 'sensitive_skin'],
                'avoid_if': []
            },
            
            'vitamin_c': {
                'name': 'Vitamin C (L-Ascorbic Acid)',
                'purpose': 'Brightens skin and provides antioxidant protection',
                'concentration': '10-20%',
                'usage': 'Apply in morning under sunscreen',
                'benefits': 'Brightens dark spots, protects from environmental damage, boosts collagen',
                'precautions': 'May cause irritation initially, store in cool, dark place',
                'suitable_for': ['dark_spots', 'wrinkles', 'dull_skin'],
                'avoid_if': ['very_sensitive_skin_initially']
            },
            
            'hyaluronic_acid': {
                'name': 'Hyaluronic Acid',
                'purpose': 'Provides intense hydration and plumps skin',
                'concentration': '1-2%',
                'usage': 'Apply to damp skin, morning and evening',
                'benefits': 'Intense hydration, plumps fine lines, improves skin barrier',
                'precautions': 'Apply to damp skin for best results',
                'suitable_for': ['dry_skin', 'wrinkles', 'texture_irregularities', 'all_skin_types'],
                'avoid_if': []
            },
            
            'azelaic_acid': {
                'name': 'Azelaic Acid',
                'purpose': 'Reduces inflammation and fades pigmentation',
                'concentration': '10-20%',
                'usage': 'Apply morning or evening, can be used daily',
                'benefits': 'Treats acne, fades dark spots, reduces redness, gentle exfoliation',
                'precautions': 'May cause mild tingling initially',
                'suitable_for': ['acne', 'dark_spots', 'sensitive_skin', 'rosacea'],
                'avoid_if': []
            },
            
            'kojic_acid': {
                'name': 'Kojic Acid',
                'purpose': 'Inhibits melanin production to lighten dark spots',
                'concentration': '1-2%',
                'usage': 'Apply in evening, use sunscreen during day',
                'benefits': 'Lightens hyperpigmentation, evens skin tone',
                'precautions': 'Increases sun sensitivity, potential for irritation',
                'suitable_for': ['dark_spots', 'melasma'],
                'avoid_if': ['very_sensitive_skin']
            },
            
            'glycolic_acid': {
                'name': 'Glycolic Acid (AHA)',
                'purpose': 'Exfoliates skin surface and stimulates renewal',
                'concentration': '5-10%',
                'usage': 'Start 1-2 times per week in evening',
                'benefits': 'Improves texture, reduces fine lines, brightens skin',
                'precautions': 'Increases sun sensitivity, may cause irritation',
                'suitable_for': ['texture_irregularities', 'wrinkles', 'dark_spots'],
                'avoid_if': ['very_sensitive_skin', 'compromised_skin_barrier']
            }
        }
    
    def _build_lifestyle_factors(self) -> Dict:
        """Build comprehensive lifestyle factor recommendations."""
        return {
            'diet': {
                'beneficial': [
                    'Antioxidant-rich foods (berries, leafy greens, tomatoes)',
                    'Omega-3 fatty acids (fish, walnuts, flaxseed)',
                    'Vitamin C sources (citrus, bell peppers, broccoli)',
                    'Zinc-rich foods (pumpkin seeds, legumes, lean meats)',
                    'Adequate water intake (8-10 glasses daily)'
                ],
                'limit': [
                    'High-glycemic foods (white bread, sugary snacks)',
                    'Dairy products (if acne-prone)',
                    'Excess alcohol consumption',
                    'Processed foods high in trans fats'
                ]
            },
            'lifestyle_habits': {
                'beneficial': [
                    'Regular exercise to improve circulation',
                    '7-9 hours quality sleep nightly',
                    'Stress management (meditation, yoga, deep breathing)',
                    'Consistent skincare routine timing',
                    'Regular face towel and pillowcase changes'
                ],
                'avoid': [
                    'Touching face throughout the day',
                    'Picking at skin or popping pimples',
                    'Sleeping with makeup on',
                    'Using dirty makeup brushes and tools',
                    'Smoking and excessive alcohol'
                ]
            },
            'environment': {
                'optimize': [
                    'Use humidifier in dry climates',
                    'Protect skin from air pollution',
                    'Maintain comfortable room temperature',
                    'Filter water if hard/chlorinated',
                    'Choose fragrance-free laundry detergent'
                ],
                'avoid': [
                    'Excessive hot water on face',
                    'Harsh environmental conditions without protection',
                    'Over-heating in indoor spaces',
                    'Direct exposure to harsh winds'
                ]
            }
        }
    
    def generate_detailed_explanation(self, analysis: ConditionAnalysis, 
                                    additional_context: Optional[Dict] = None) -> DetailedExplanation:
        """Generate comprehensive, personalized explanation for a condition."""
        
        condition_type = analysis.condition_type
        condition_data = self.condition_database.get(condition_type, {})
        
        if not condition_data:
            return self._create_generic_explanation(analysis)
        
        # Generate severity-specific explanation
        severity_explanation = self._generate_severity_explanation(analysis, condition_data)
        
        # Select most relevant causes based on analysis features
        detailed_causes = self._select_relevant_causes(analysis, condition_data)
        
        # Generate personalized ingredient recommendations
        recommended_ingredients = self._generate_ingredient_recommendations(analysis, condition_data)
        
        # Generate specific habits to avoid/include
        habits_to_avoid = self._generate_habits_to_avoid(analysis, condition_data)
        habits_to_include = self._generate_habits_to_include(analysis, condition_data)
        
        # Generate treatment timeline
        treatment_timeline = condition_data.get('timeline_expectations', {})
        
        # Generate confidence explanation
        confidence_explanation = self._generate_confidence_explanation(analysis)
        
        return DetailedExplanation(
            condition_name=condition_data.get('user_friendly_name', condition_type.replace('_', ' ').title()),
            user_friendly_description=condition_data.get('description', 'Skin condition requiring attention'),
            severity_explanation=severity_explanation,
            detailed_causes=detailed_causes,
            recommended_ingredients=recommended_ingredients,
            habits_to_avoid=habits_to_avoid,
            habits_to_include=habits_to_include,
            treatment_timeline=treatment_timeline,
            when_to_see_dermatologist=condition_data.get('dermatologist_consultation', []),
            lifestyle_factors=self._generate_lifestyle_recommendations(analysis),
            prevention_strategies=condition_data.get('prevention_strategies', []),
            confidence_explanation=confidence_explanation
        )
    
    def _generate_severity_explanation(self, analysis: ConditionAnalysis, condition_data: Dict) -> str:
        """Generate severity-specific explanation."""
        severity_descriptions = condition_data.get('severity_descriptions', {})
        base_description = severity_descriptions.get(analysis.severity, 'Condition detected')
        
        # Add analysis-specific details
        visual_features = analysis.visual_features
        location_info = ""
        
        if analysis.location_distribution:
            most_affected = max(analysis.location_distribution.items(), key=lambda x: x[1])
            location_info = f" The condition is most prominent in the {most_affected[0].replace('_', ' ')} area."
        
        area_info = f" Approximately {analysis.affected_area_percentage:.1f}% of the analyzed skin area is affected."
        
        return f"{base_description}.{location_info}{area_info}"
    
    def _select_relevant_causes(self, analysis: ConditionAnalysis, condition_data: Dict) -> List[Dict]:
        """Select most relevant causes based on analysis features."""
        all_causes = condition_data.get('detailed_causes', [])
        
        # For now, return top causes based on likelihood
        # In future, this could be more sophisticated based on visual features
        relevant_causes = sorted(all_causes, key=lambda x: self._cause_relevance_score(x, analysis), reverse=True)
        
        return relevant_causes[:4]  # Return top 4 most relevant causes
    
    def _cause_relevance_score(self, cause: Dict, analysis: ConditionAnalysis) -> float:
        """Calculate relevance score for a cause based on analysis."""
        base_score = {
            'Very Common': 0.9,
            'Common': 0.7,
            'Moderate': 0.5,
            'Less Common': 0.3
        }.get(cause.get('likelihood', 'Moderate'), 0.5)
        
        # Adjust score based on analysis features (simplified for now)
        if analysis.severity == ConditionSeverity.SEVERE:
            base_score += 0.1
        
        return base_score
    
    def _generate_ingredient_recommendations(self, analysis: ConditionAnalysis, condition_data: Dict) -> List[Dict]:
        """Generate personalized ingredient recommendations."""
        condition_type = analysis.condition_type
        suitable_ingredients = []
        
        for ingredient_key, ingredient_data in self.ingredient_library.items():
            if condition_type in ingredient_data.get('suitable_for', []):
                # Customize the recommendation based on severity
                customized_usage = self._customize_ingredient_usage(ingredient_data, analysis)
                
                suitable_ingredients.append({
                    'ingredient': ingredient_data['name'],
                    'purpose': ingredient_data['purpose'],
                    'usage': customized_usage,
                    'concentration': ingredient_data['concentration'],
                    'benefits': ingredient_data['benefits'],
                    'precautions': ingredient_data['precautions']
                })
        
        # Sort by effectiveness for this condition (simplified scoring)
        suitable_ingredients.sort(key=lambda x: self._ingredient_effectiveness_score(x, analysis), reverse=True)
        
        return suitable_ingredients[:4]  # Return top 4 recommendations
    
    def _customize_ingredient_usage(self, ingredient_data: Dict, analysis: ConditionAnalysis) -> str:
        """Customize ingredient usage instructions based on condition severity."""
        base_usage = ingredient_data['usage']
        
        if analysis.severity == ConditionSeverity.MILD:
            if 'start' in base_usage.lower():
                return base_usage + " - Start with minimal application to test tolerance"
        elif analysis.severity == ConditionSeverity.SEVERE:
            if 'gradually' in base_usage.lower():
                return base_usage + " - May increase frequency as tolerated for more intensive treatment"
        
        return base_usage
    
    def _ingredient_effectiveness_score(self, ingredient: Dict, analysis: ConditionAnalysis) -> float:
        """Score ingredient effectiveness for specific condition."""
        # Simplified scoring based on ingredient priority for conditions
        priority_ingredients = {
            'acne': ['Salicylic Acid (BHA)', 'Niacinamide (Vitamin B3)', 'Azelaic Acid'],
            'wrinkles': ['Retinol (Vitamin A)', 'Vitamin C (L-Ascorbic Acid)', 'Hyaluronic Acid'],
            'dark_spots': ['Vitamin C (L-Ascorbic Acid)', 'Kojic Acid', 'Azelaic Acid'],
            'texture_irregularities': ['Glycolic Acid (AHA)', 'Retinol (Vitamin A)', 'Salicylic Acid (BHA)']
        }
        
        condition_priorities = priority_ingredients.get(analysis.condition_type, [])
        ingredient_name = ingredient['ingredient']
        
        if ingredient_name in condition_priorities:
            return 1.0 - (condition_priorities.index(ingredient_name) * 0.2)
        
        return 0.5  # Default score
    
    def _generate_habits_to_avoid(self, analysis: ConditionAnalysis, condition_data: Dict) -> List[Dict]:
        """Generate specific habits to avoid with explanations."""
        condition_type = analysis.condition_type
        
        # Base habits for all conditions
        base_habits = [
            {
                'habit': 'Touching or picking at affected areas',
                'reason': 'Introduces bacteria and can worsen inflammation',
                'impact_level': 'High'
            },
            {
                'habit': 'Using harsh or fragranced products',
                'reason': 'Can irritate skin and disrupt the skin barrier',
                'impact_level': 'Moderate'
            }
        ]
        
        # Condition-specific habits
        condition_specific = {
            'acne': [
                {
                    'habit': 'Over-cleansing (more than twice daily)',
                    'reason': 'Strips natural oils, causing skin to produce more sebum',
                    'impact_level': 'High'
                },
                {
                    'habit': 'Using comedogenic makeup and skincare',
                    'reason': 'Clogs pores and can trigger new breakouts',
                    'impact_level': 'High'
                }
            ],
            'wrinkles': [
                {
                    'habit': 'Sleeping on your side or stomach',
                    'reason': 'Creates compression lines that can become permanent over time',
                    'impact_level': 'Moderate'
                },
                {
                    'habit': 'Skipping sunscreen, even indoors',
                    'reason': 'UV exposure accelerates collagen breakdown',
                    'impact_level': 'Very High'
                }
            ],
            'dark_spots': [
                {
                    'habit': 'Going outside without SPF protection',
                    'reason': 'UV exposure darkens existing spots and creates new ones',
                    'impact_level': 'Very High'
                },
                {
                    'habit': 'Picking at acne or other skin lesions',
                    'reason': 'Can cause post-inflammatory hyperpigmentation',
                    'impact_level': 'High'
                }
            ]
        }
        
        specific_habits = condition_specific.get(condition_type, [])
        return base_habits + specific_habits
    
    def _generate_habits_to_include(self, analysis: ConditionAnalysis, condition_data: Dict) -> List[Dict]:
        """Generate specific beneficial habits with implementation details."""
        condition_type = analysis.condition_type
        
        # Base habits for all conditions
        base_habits = [
            {
                'habit': 'Consistent daily skincare routine',
                'benefit': 'Maintains skin health and maximizes treatment effectiveness',
                'implementation': 'Same time each morning and evening',
                'frequency': 'Daily'
            },
            {
                'habit': 'Gentle cleansing with appropriate cleanser',
                'benefit': 'Removes impurities without disrupting skin barrier',
                'implementation': 'Use lukewarm water and gentle circular motions',
                'frequency': 'Twice daily'
            }
        ]
        
        # Condition-specific habits
        condition_specific = {
            'acne': [
                {
                    'habit': 'Regular pillowcase changes',
                    'benefit': 'Reduces bacterial buildup that can contribute to breakouts',
                    'implementation': 'Change pillowcase every 2-3 days',
                    'frequency': '2-3 times weekly'
                },
                {
                    'habit': 'Stress management practices',
                    'benefit': 'Reduces cortisol levels that can worsen acne',
                    'implementation': 'Try meditation, yoga, or deep breathing exercises',
                    'frequency': 'Daily, 10-15 minutes'
                }
            ],
            'wrinkles': [
                {
                    'habit': 'Daily broad-spectrum sunscreen application',
                    'benefit': 'Prevents further collagen damage and photoaging',
                    'implementation': 'Apply SPF 30+ every morning, reapply every 2 hours',
                    'frequency': 'Daily, multiple applications'
                },
                {
                    'habit': 'Facial massage with moisturizer',
                    'benefit': 'Improves circulation and may help with lymphatic drainage',
                    'implementation': 'Gentle upward strokes while applying moisturizer',
                    'frequency': 'Daily, evening routine'
                }
            ],
            'dark_spots': [
                {
                    'habit': 'Consistent vitamin C serum application',
                    'benefit': 'Brightens skin and provides antioxidant protection',
                    'implementation': 'Apply in morning before sunscreen',
                    'frequency': 'Daily'
                },
                {
                    'habit': 'Wearing protective clothing outdoors',
                    'benefit': 'Additional protection beyond sunscreen',
                    'implementation': 'Wide-brimmed hats, UV-protective clothing',
                    'frequency': 'When outdoors for extended periods'
                }
            ]
        }
        
        specific_habits = condition_specific.get(condition_type, [])
        return base_habits + specific_habits
    
    def _generate_lifestyle_recommendations(self, analysis: ConditionAnalysis) -> Dict[str, List[str]]:
        """Generate lifestyle factor recommendations."""
        base_recommendations = {
            'dietary_suggestions': self.lifestyle_factors['diet']['beneficial'][:3],
            'habits_to_adopt': self.lifestyle_factors['lifestyle_habits']['beneficial'][:3],
            'environmental_factors': self.lifestyle_factors['environment']['optimize'][:3]
        }
        
        # Add condition-specific recommendations
        if analysis.condition_type == 'acne':
            base_recommendations['dietary_suggestions'].extend([
                'Consider reducing dairy intake if breakouts worsen',
                'Limit high-glycemic foods that may trigger inflammation'
            ])
        elif analysis.condition_type == 'wrinkles':
            base_recommendations['habits_to_adopt'].extend([
                'Use silk pillowcases to reduce friction',
                'Practice facial relaxation to minimize expression lines'
            ])
        
        return base_recommendations
    
    def _generate_confidence_explanation(self, analysis: ConditionAnalysis) -> str:
        """Generate explanation for confidence level."""
        confidence = analysis.confidence
        
        if confidence >= 0.8:
            base_explanation = "Very high confidence - Multiple clear indicators detected"
        elif confidence >= 0.6:
            base_explanation = "High confidence - Several characteristic features identified"
        elif confidence >= 0.4:
            base_explanation = "Moderate confidence - Some indicators present"
        else:
            base_explanation = "Lower confidence - Limited indicators detected"
        
        # Add details about what contributed to confidence
        features_info = ""
        if hasattr(analysis, 'visual_features') and analysis.visual_features:
            feature_count = len([k for k, v in analysis.visual_features.items() if v])
            features_info = f" Based on {feature_count} visual characteristics analyzed."
        
        return base_explanation + features_info
    
    def _create_generic_explanation(self, analysis: ConditionAnalysis) -> DetailedExplanation:
        """Create generic explanation for unknown conditions."""
        return DetailedExplanation(
            condition_name=analysis.condition_type.replace('_', ' ').title(),
            user_friendly_description="Skin condition requiring attention and care",
            severity_explanation=f"Condition detected with {analysis.confidence:.1%} confidence",
            detailed_causes=[
                {
                    'cause': 'Multiple factors',
                    'explanation': 'Various environmental and genetic factors may contribute to this condition',
                    'likelihood': 'Variable'
                }
            ],
            recommended_ingredients=[
                {
                    'ingredient': 'Gentle moisturizer',
                    'purpose': 'Maintain skin barrier function',
                    'usage': 'Apply twice daily',
                    'concentration': 'As needed'
                }
            ],
            habits_to_avoid=[
                {
                    'habit': 'Harsh skincare products',
                    'reason': 'Can worsen skin irritation',
                    'impact_level': 'Moderate'
                }
            ],
            habits_to_include=[
                {
                    'habit': 'Consistent gentle skincare routine',
                    'benefit': 'Supports skin health and recovery',
                    'implementation': 'Daily morning and evening',
                    'frequency': 'Daily'
                }
            ],
            treatment_timeline={'immediate': '2-4 weeks - Basic improvement with gentle care'},
            when_to_see_dermatologist=['If condition persists or worsens'],
            lifestyle_factors={'general_care': ['Maintain healthy diet', 'Stay hydrated', 'Get adequate sleep']},
            prevention_strategies=['Consistent skincare routine', 'Sun protection'],
            confidence_explanation=f"Analysis confidence: {analysis.confidence:.1%}"
        )


def main():
    """Example usage of the detailed explanation engine."""
    from intelligent_analyzer import ConditionAnalysis, ConditionSeverity
    
    # Create example analysis
    example_analysis = ConditionAnalysis(
        condition_type='acne',
        confidence=0.85,
        severity=ConditionSeverity.MODERATE,
        affected_area_percentage=12.5,
        visual_features={
            'lesion_count': 15,
            'average_redness': 0.7,
            'average_elevation': 0.6
        },
        location_distribution={'forehead': 8, 'left_cheek': 4, 'right_cheek': 3},
        recommendations_priority='high'
    )
    
    # Generate explanation
    engine = DetailedExplanationEngine()
    explanation = engine.generate_detailed_explanation(example_analysis)
    
    print("Detailed Explanation Engine initialized")
    print(f"Condition: {explanation.condition_name}")
    print(f"Severity: {explanation.severity_explanation}")
    print(f"Causes identified: {len(explanation.detailed_causes)}")
    print(f"Ingredients recommended: {len(explanation.recommended_ingredients)}")
    

if __name__ == "__main__":
    main()