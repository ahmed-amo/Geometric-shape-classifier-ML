import cv2
import numpy as np
import pickle

# You should copy-paste these functions from your original notebook
# (they're required for feature extraction)
def preprocess_image(img, img_size=224):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    resized = cv2.resize(binary, (img_size, img_size))
    normalized = resized / 255.0
    return normalized


def extract_features(images):
    features = []
    for img in images:
        img_uint8 = (img * 255).astype(np.uint8)
        contours, _ = cv2.findContours(img_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            features.append([0] * 10)
            continue
            
        contour = max(contours, key=cv2.contourArea)
        
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        
        epsilon = 0.04 * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)
        num_vertices = len(approx)
        
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h if h > 0 else 0
        extent = area / (w * h) if (w * h) > 0 else 0
        
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        moments = cv2.moments(contour)
        hu_moments = cv2.HuMoments(moments).flatten()[:3]
        
        feature_vector = [
            area / 10000,
            perimeter / 1000,
            circularity,
            num_vertices,
            aspect_ratio,
            extent,
            solidity,
            hu_moments[0],
            hu_moments[1],
            hu_moments[2]
        ]
        features.append(feature_vector)
    
    return np.array(features)


# Global models (loaded once)
MODELS = {}

def load_models():
    base = "models/"
    MODELS["svm_shape"]    = pickle.load(open(base + "svm_shape_model.pkl", "rb"))
    MODELS["rf_shape"]     = pickle.load(open(base + "rf_shape_model.pkl", "rb"))
    MODELS["knn_shape"]    = pickle.load(open(base + "knn_shape_model.pkl", "rb"))
    MODELS["svm_quality"]  = pickle.load(open(base + "svm_quality_model.pkl", "rb"))
    MODELS["rf_quality"]   = pickle.load(open(base + "rf_quality_model.pkl", "rb"))
    MODELS["knn_quality"]  = pickle.load(open(base + "knn_quality_model.pkl", "rb"))


SHAPE_NAMES = ['Triangle', 'Square', 'Circle']
QUALITY_NAMES = ['Perfect', 'Medium', 'Irregular']


def predict_shape_quality(image_bytes, model_name="rf"):
    # Convert bytes → OpenCV image
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return None, None, "Cannot read image"

    processed = preprocess_image(img)
    features = extract_features([processed])[0].reshape(1, -1)

    shape_model = MODELS[f"{model_name}_shape"]
    quality_model = MODELS[f"{model_name}_quality"]

    shape_idx = shape_model.predict(features)[0]
    quality_idx = quality_model.predict(features)[0]

    return (
        SHAPE_NAMES[shape_idx],
        QUALITY_NAMES[quality_idx],
        None
    )