# Web frontend for AI Skincare Assistant - GlowAI Dark Theme & Animations
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse
import tempfile, os, uvicorn
from ai_skincare_pipeline import AISkincarePipeline

app = FastAPI(title="GlowAI - Your Personal AI Skincare Expert")
pipeline = AISkincarePipeline()

@app.get("/", response_class=HTMLResponse)
async def home():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>GlowAI</title>
<style>
*{margin:0;padding:0;box-sizing:border-box;}
body{font-family:'Segoe UI',sans-serif;background:#121212;color:#e0e0e0;min-height:100vh;padding:20px;}
.container{max-width:1000px;margin:0 auto;}
.header{text-align:center;padding:30px 10px;animation:fadeIn 1s ease forwards;}
.header h1{color:#00c4cc;font-size:2.8em;margin-bottom:10px;}
.header p{color:#00f2ff;font-size:1.2em;opacity:0.8;}
.upload-section{text-align:center;margin:30px 0;}
.upload-area{border:2px dashed #00c4cc;border-radius:15px;padding:40px;margin:20px auto;max-width:500px;cursor:pointer;transition:all 0.3s ease;background:#1e1e1e;}
.upload-area:hover,.upload-area.dragover{border-color:#00f2ff;box-shadow:0 0 20px #00c4cc55;transform:scale(1.02);}
.upload-icon{font-size:3em;margin-bottom:10px;}
.file-input{display:none;}
.btn{background:linear-gradient(90deg,#00c4cc,#00f2ff);color:#121212;border:none;padding:15px 30px;border-radius:25px;font-size:1em;cursor:pointer;transition:all 0.3s ease;margin:10px 0;}
.btn:hover{transform:translateY(-3px);box-shadow:0 8px 20px #00c4cc55;}
.btn:disabled{background:#555;cursor:not-allowed;}
.skin-type-options{display:flex;justify-content:center;flex-wrap:wrap;gap:10px;margin-top:15px;}
.skin-type-option{padding:10px 20px;border-radius:20px;border:2px solid #555;cursor:pointer;transition:all 0.3s ease;background:#1e1e1e;color:#ccc;}
.skin-type-option.selected,.skin-type-option:hover{border-color:#00c4cc;background:#00c4cc;color:#121212;}
.loading{text-align:center;margin:20px 0;display:none;}
.loading-spinner{border:4px solid #333;border-top:4px solid #00c4cc;border-radius:50%;width:50px;height:50px;animation:spin 1s linear infinite;margin:0 auto 15px;}
@keyframes spin{0%{transform:rotate(0deg);}100%{transform:rotate(360deg);}}
@keyframes fadeIn{0%{opacity:0;}100%{opacity:1;}}
.results{display:none;margin-top:30px;}
.result-card{background:#1e1e1e;padding:25px;margin:15px 0;border-radius:15px;box-shadow:0 4px 15px #00000055;animation:fadeIn 1s ease forwards;opacity:0;}
.result-card h3{color:#00f2ff;margin-bottom:10px;}
.result-card h4{color:#00c4cc;margin-top:15px;margin-bottom:8px;}
.insights-list{list-style:none;padding:0;}
.insights-list li{margin:8px 0;padding:10px;border-radius:10px;background:#2a2a2a;border-left:4px solid #00c4cc;}
.progress-bar-container{background:#2a2a2a;border-radius:15px;overflow:hidden;margin:8px 0;}
.progress-bar{height:20px;background:linear-gradient(90deg,#00c4cc,#00f2ff);width:0%;transition:width 1s ease;}
.card-row{display:flex;flex-wrap:wrap;gap:15px;margin-top:10px;}
.card-col{flex:1 1 45%;}
</style>
</head>
<body>
<div class="container">
<div class="header"><h1>GlowAI</h1><p>Your Personal AI Skincare Expert</p></div>
<div class="upload-section">
<h2>Upload Your Face Photo</h2>
<div class="upload-area" onclick="document.getElementById('file-input').click()"><div class="upload-icon">📸</div><p><strong>Click to upload</strong> or drag & drop</p></div>
<input type="file" id="file-input" class="file-input" accept="image/*">
<div class="skin-type-options">
<div class="skin-type-option selected" data-type="normal">Normal</div>
<div class="skin-type-option" data-type="oily">Oily</div>
<div class="skin-type-option" data-type="dry">Dry</div>
<div class="skin-type-option" data-type="combination">Combination</div>
<div class="skin-type-option" data-type="sensitive">Sensitive</div>
</div>
<button class="btn" id="analyze-btn" disabled>🔍 Analyze My Skin</button>
</div>
<div class="loading" id="loading"><div class="loading-spinner"></div><p>Analyzing your skin...</p></div>
<div id="resultsContainer"></div>
<div class="results" id="results"></div>
</div>
<script>
let selectedFile=null;let selectedSkinType='normal';
const fileInput=document.getElementById('file-input');
const analyzeBtn=document.getElementById('analyze-btn');
const uploadArea=document.querySelector('.upload-area');
const loading=document.getElementById('loading');
const results=document.getElementById('results');

fileInput.addEventListener('change',e=>{const file=e.target.files[0];if(file&&file.type.startsWith('image/')){selectedFile=file;analyzeBtn.disabled=false;}});
uploadArea.addEventListener('dragover',e=>{e.preventDefault();uploadArea.classList.add('dragover');});
uploadArea.addEventListener('dragleave',()=>uploadArea.classList.remove('dragover'));
uploadArea.addEventListener('drop',e=>{e.preventDefault();uploadArea.classList.remove('dragover');const file=e.dataTransfer.files[0];if(file&&file.type.startsWith('image/')){selectedFile=file;fileInput.files=e.dataTransfer.files;analyzeBtn.disabled=false;}});

document.querySelectorAll('.skin-type-option').forEach(o=>o.addEventListener('click',function(){document.querySelectorAll('.skin-type-option').forEach(x=>x.classList.remove('selected'));this.classList.add('selected');selectedSkinType=this.dataset.type;}));

analyzeBtn.addEventListener('click',async()=>{
if(!selectedFile)return;
loading.style.display='block';results.style.display='none';analyzeBtn.disabled=true;
const formData=new FormData();formData.append('image',selectedFile);formData.append('skin_type',selectedSkinType);
try{
const response=await fetch('/analyze',{method:'POST',body:formData});
const result=await response.json();
displayResults(result);
}catch(err){results.innerHTML='<p style="color:red;">Failed to analyze image.</p>';console.error(err);}
finally{loading.style.display='none';analyzeBtn.disabled=false;}
});

function displayResults(results) {
    const container = document.getElementById("resultsContainer");
    container.innerHTML = ""; // clear previous results

    if (!results) {
        container.innerHTML = "<p>No results to display.</p>";
        return;
    }

    // ----- Facial Analysis -----
    const faceAnalysis = results.facial_analysis || {};
    const faceCard = document.createElement("div");
    faceCard.className = "result-card";
    faceCard.innerHTML = `
        <h3>Facial Analysis</h3>
        <p>Face detected: ${faceAnalysis.face_detected ?? "N/A"}</p>
        <p>Skin regions extracted: ${faceAnalysis.skin_regions_extracted ?? 0}</p>
        <p>Texture score: ${faceAnalysis.texture_analysis?.texture_score ?? "N/A"}</p>
    `;
    container.appendChild(faceCard);

    // ----- Condition Analysis -----
    const condAnalysis = results.condition_analysis || {};
    const condCard = document.createElement("div");
    condCard.className = "result-card";
    const detectedConditions = condAnalysis.detected_conditions || [];
    const classifiedConditions = condAnalysis.classified_conditions || [];

    condCard.innerHTML = `
        <h3>Condition Analysis</h3>
        <p>Total conditions detected: ${condAnalysis.total_conditions ?? detectedConditions.length}</p>
        <p>Detected conditions: ${detectedConditions.map(c => c.condition_type ?? c ?? "Unknown").join(", ") || "None"}</p>
        <p>Classified conditions: ${classifiedConditions.map(c => c.condition_type ?? c ?? "Unknown").join(", ") || "None"}</p>
    `;
    container.appendChild(condCard);

    // ----- Recommendations -----
    const recommendations = results.recommendations || {};
    const products = recommendations.products || [];
    const lifestyleTips = recommendations.lifestyle_tips || [];

    const recCard = document.createElement("div");
    recCard.className = "result-card";
    recCard.innerHTML = `
        <h3>Recommendations</h3>
        <p><strong>Products:</strong></p>
        <ul>
            ${products.map(prod => `<li>${prod?.name ?? "Unnamed"} → Ingredients: ${prod?.key_ingredients?.join(", ") || "N/A"}</li>`).join("") || "<li>None</li>"}
        </ul>
        <p><strong>Lifestyle Tips:</strong></p>
        <ul>
            ${lifestyleTips.map(tip => `<li>${tip}</li>`).join("") || "<li>None</li>"}
        </ul>
    `;
    container.appendChild(recCard);

    // ----- Confidence -----
    const confidence = results.confidence_scoring || {};
    const confCard = document.createElement("div");
    confCard.className = "result-card";
    confCard.innerHTML = `
        <h3>Confidence Scoring</h3>
        <p>Overall confidence: ${confidence.overall_confidence?.toFixed(2) ?? "N/A"}</p>
        <p>Confidence level: ${confidence.confidence_level ?? "N/A"}</p>
        <p>Analysis reliability: ${confidence.analysis_reliability ?? "N/A"}</p>
    `;
    container.appendChild(confCard);
}

</script>
</body>
</html>
"""

@app.post("/analyze")
async def analyze_skin(image: UploadFile = File(...), skin_type: str = Form("normal")):
    if not image.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Invalid file type")
    with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
        tmp_file.write(await image.read())
        tmp_path = tmp_file.name
    try:
        return pipeline.analyze_image(tmp_path, skin_type)
    finally:
        try: os.unlink(tmp_path)
        except: pass
        
        
if __name__ == "__main__":
    print("🌐 Starting AI Skincare Assistant Web App...")
    print("📍 Open your browser and go to: http://localhost:8000")
    print("🛑 Press Ctrl+C to stop the server")

if __name__=="__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
