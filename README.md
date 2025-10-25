# AI Skincare Assistant 🧴✨

A comprehensive AI-powered skincare assistant that analyzes facial images, detects skin conditions, and provides personalized skincare recommendations with progress tracking capabilities.

## 🌟 Features

### Core Analysis
- **🔬 Facial Detection & Analysis**: Advanced computer vision to detect and analyze facial features
- **📊 Condition Detection**: Identifies blemishes, acne, wrinkles, dark spots, and texture irregularities
- **⚡ Severity Assessment**: Classifies conditions as mild, moderate, or severe with confidence scores
- **🎯 Cause Insights**: Explains potential causes and contributing factors

### Personalized Recommendations
- **💡 Smart Recommendations**: Personalized skincare routines based on detected conditions and skin type
- **🧴 Product Suggestions**: Specific ingredient recommendations with usage instructions
- **📋 Routine Planning**: Morning and evening skincare routine templates
- **🏠 Lifestyle Advice**: Dietary, environmental, and lifestyle recommendations

### Progress Tracking
- **📈 Trend Analysis**: Compare results over time without storing images
- **📊 Improvement Scoring**: Quantified progress assessment (0-100 scale)
- **🔄 Historical Insights**: Track condition changes and treatment effectiveness
- **💾 Export/Import**: Backup and restore progress data

### Privacy & Security
- **🔒 No Image Storage**: Images are analyzed but never stored
- **🛡️ Privacy First**: Only analysis metadata is retained for progress tracking
- **🗂️ Structured Output**: All results in clean JSON format for easy integration

## 🚀 Quick Start

### Installation

1. **Clone or download the project**:
   ```bash
   git clone <repository-url>
   cd ai_skincare_assistant
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Basic usage**:
   ```python
   from skincare_assistant import AISkincareAssistant
   
   # Initialize the assistant
   assistant = AISkincareAssistant()
   
   # Analyze an image
   result = assistant.analyze_skin("path/to/face_image.jpg", skin_type="combination")
   
   print(result)
   ```

### Quick Analysis Function
For simple use cases:
```python
from skincare_assistant import analyze_skin_quick

result = analyze_skin_quick("path/to/face_image.jpg", "oily")
```

## 📋 System Requirements

- Python 3.8+
- OpenCV 4.8+
- MediaPipe 0.10+
- NumPy, PIL, scikit-image
- Optional: FastAPI for web integration

## 🎯 Usage Examples

### Basic Analysis
```python
assistant = AISkincareAssistant()

result = assistant.analyze_skin(
    image_path="selfie.jpg",
    skin_type="sensitive",
    user_id="user123"
)

# Access key information
print(f"Skin health score: {result['overall_assessment']['skin_health_score']}")
print(f"Conditions detected: {result['facial_analysis']['total_conditions_detected']}")
print(f"Key insights: {result['key_insights']}")
```

### Progress Tracking
```python
# Enable progress tracking
assistant = AISkincareAssistant(enable_progress_tracking=True)

# Analyze multiple times over weeks/months
session1 = assistant.analyze_skin("week1_photo.jpg", "normal")
session2 = assistant.analyze_skin("week4_photo.jpg", "normal") 
session3 = assistant.analyze_skin("week8_photo.jpg", "normal")

# Get progress analysis
progress = assistant.get_progress_summary(days_back=60)
print(f"Improvement score: {progress['improvement_score']['score']}")
print(f"Trend: {progress['overall_progress']['trend_direction']}")
```

### Ingredient Information
```python
# Look up specific ingredients
retinol_info = assistant.get_ingredient_information("retinol")
salicylic_info = assistant.get_ingredient_information("salicylic acid")

print(f"Retinol benefits: {retinol_info['ingredient']['benefits']}")
print(f"Salicylic acid usage: {salicylic_info['ingredient']['usage_notes']}")
```

### Web API Integration
```python
from fastapi import FastAPI, UploadFile, File
from skincare_assistant import AISkincareAssistant
import tempfile
import os

app = FastAPI()
assistant = AISkincareAssistant()

@app.post("/analyze/")
async def analyze_skin_api(image: UploadFile = File(...), skin_type: str = "normal"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        contents = await image.read()
        tmp_file.write(contents)
        tmp_path = tmp_file.name
    
    try:
        result = assistant.analyze_skin(tmp_path, skin_type)
        return result
    finally:
        os.unlink(tmp_path)
```

## 📊 Response Structure

The assistant returns comprehensive JSON responses:

```json
{
  "metadata": {
    "analysis_timestamp": "2024-08-14T16:24:40.123456",
    "assistant_version": "1.0.0",
    "session_id": "session_20240814_162440_0",
    "skin_type": "combination",
    "privacy_notice": "No images are stored..."
  },
  "facial_analysis": {
    "face_detected": true,
    "total_conditions_detected": 3,
    "texture_analysis": {
      "texture_roughness": 0.25,
      "texture_variation": 0.18
    }
  },
  "detected_conditions": {
    "raw_detections": [...],
    "classified_conditions": [...],
    "summary": {
      "total_conditions": 3,
      "severity_distribution": {"mild": 2, "moderate": 1, "severe": 0},
      "overall_assessment": "Minor concerns detected"
    }
  },
  "recommendations": {
    "analysis_summary": {...},
    "product_recommendations": {...},
    "lifestyle_recommendations": {...}
  },
  "progress_tracking": {...},
  "key_insights": [
    "📊 3 condition(s) detected - manageable with proper routine",
    "🎯 Targeted treatment recommended"
  ],
  "overall_assessment": {
    "skin_health_score": 85,
    "consultation_recommended": false
  }
}
```

## 🎨 Supported Skin Conditions

- **Acne & Blemishes**: Inflammatory lesions, clogged pores
- **Wrinkles & Fine Lines**: Age-related changes, expression lines
- **Dark Spots**: Hyperpigmentation, sun damage, post-inflammatory marks
- **Texture Issues**: Roughness, unevenness, enlarged pores
- **Overall Skin Health**: Hydration, elasticity, general condition

## 🧪 Supported Skin Types

- **Normal**: Balanced oil production, minimal sensitivity
- **Oily**: Excess sebum, prone to acne
- **Dry**: Low oil production, potential flaking
- **Combination**: Mixed oily and dry areas
- **Sensitive**: Reactive to products, easily irritated

## 📈 Progress Tracking Features

- **Trend Analysis**: Improving, stable, or worsening conditions
- **Condition Tracking**: Monitor specific issues over time
- **Improvement Scoring**: 0-100 scale with detailed factors
- **Historical Data**: Export/import for backup
- **Privacy Compliant**: No images stored, only analysis metadata

## 🛠️ Advanced Configuration

### Custom Progress Tracking
```python
# Custom retention period
assistant = AISkincareAssistant(
    enable_progress_tracking=True,
    progress_history_days=180  # 6 months of data
)

# Export progress data
backup = assistant.export_progress_data()

# Import progress data
assistant.import_progress_data(backup)
```

### System Information
```python
info = assistant.get_system_info()
print(f"Supported conditions: {info['detection_capabilities']['supported_conditions']}")
print(f"Privacy features: {info['privacy_features']}")
```

## 🔧 Architecture

The system consists of several key components:

1. **`image_analyzer.py`**: Core facial detection and condition analysis
2. **`condition_classifier.py`**: Classification and severity assessment
3. **`recommendations_engine.py`**: Personalized recommendations and routines
4. **`progress_tracker.py`**: Historical analysis and trend tracking
5. **`skincare_assistant.py`**: Main coordinator and API interface

## 🚦 Error Handling

The assistant provides comprehensive error handling:

```python
result = assistant.analyze_skin("invalid_path.jpg")
if result.get("status") == "error":
    print(f"Error: {result['error']['message']}")
    print(f"Suggestions: {result['suggestions']}")
```

## 🎯 Use Cases

- **Personal Skincare**: Track your skin health journey
- **Beauty Apps**: Integrate AI analysis into mobile/web apps
- **Telehealth**: Remote skin assessment for healthcare
- **Product Testing**: Monitor skincare product effectiveness
- **Research**: Collect anonymized skin health data

## 🔒 Privacy & Ethics

- **No Image Storage**: Images are processed and immediately discarded
- **Metadata Only**: Only analysis results are stored for progress tracking
- **User Control**: Full export/import capabilities for data portability
- **Transparent AI**: Clear confidence scores and uncertainty handling
- **Medical Disclaimer**: Not a replacement for professional dermatological advice

## 📝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

Freeze them into a requirements file
venv is active:

# Windows PowerShell
.\venv\Scripts\Activate
pip list
pip freeze > requirements.txt


To use this project on another system:
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip list
pip freeze > requirements.txt
python


## 🤝 Support

For questions, issues, or feature requests:
- Open an issue on GitHub
- Check the `example_usage.py` for comprehensive examples
- Review the inline documentation in each module

## ⚠️ Medical Disclaimer

This AI Skincare Assistant is designed for educational and informational purposes only. It is not intended to diagnose, treat, cure, or prevent any skin condition or disease. Always consult with a qualified dermatologist or healthcare professional for proper medical advice and treatment of skin concerns.

---


