from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from predict import load_models, predict_shape_quality
from typing import Optional
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models on startup, cleanup on shutdown"""
    try:
        load_models()
        print("✓ Models loaded successfully")
    except Exception as e:
        print(f"✗ Error loading models: {e}")
    yield
    # Cleanup code here (if needed)
    print("Shutting down...")

app = FastAPI(title="Shape Quality Predictor API", lifespan=lifespan)

# Add CORS middleware (useful for frontend development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the static folder (contains index.html)
app.mount("/static", StaticFiles(directory="static", html=True), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML page"""
    try:
        with open("static/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html not found")

@app.post("/predict")
async def predict(
    file: UploadFile = File(...), 
    model: Optional[str] = Form("rf")
):
    """
    Predict shape and quality from uploaded image
    
    Parameters:
    - file: Image file (JPG, PNG, etc.)
    - model: Model to use (rf, svm, or knn). Default: rf
    """
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400, 
            detail="File must be an image"
        )
    
    try:
        contents = await file.read()
        
        # Normalize model name
        model = model.lower().strip()
        valid_models = ["rf", "svm", "knn"]
        
        if model not in valid_models:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model. Choose from: {', '.join(valid_models)}"
            )

        shape, quality, error = predict_shape_quality(contents, model_name=model)

        if error:
            raise HTTPException(status_code=500, detail=error)

        model_display = {
            "rf": "Random Forest",
            "svm": "Support Vector Machine",
            "knn": "K-Nearest Neighbors"
        }[model]

        return {
            "success": True,
            "shape": shape,
            "quality": quality,
            "model_used": model_display,
            "filename": file.filename
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models": ["rf", "svm", "knn"]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)