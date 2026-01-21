"""
Spark ML Model Inference Service
Serves predictions from Spark ML pipeline
"""

import os
import json
import logging
from pathlib import Path
from flask import Flask, request, jsonify
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_PATH = "/opt/models/ml_spark/pipeline_model"
INTERPRETABILITY_PATH = "/opt/models/ml_spark/interpretability.json"

# ============================================================================
# SPARK SESSION
# ============================================================================

# Use local mode for inference service (model is mounted locally)
# For distributed processing, we could use spark_master_url, but local is simpler for inference
spark_master_url = os.getenv("SPARK_MASTER_URL", "local[*]")

spark = SparkSession.builder \
    .appName("TextMiningInference") \
    .master("local[*]") \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.driver.host", "localhost") \
    .config("spark.executor.memory", "2g") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

logger.info(f"Spark session created in mode: {spark.sparkContext.master}")

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    """Load Spark ML pipeline model"""
    try:
        # Use absolute path with file:// protocol to ensure Spark can find it
        import pathlib
        abs_model_path = pathlib.Path(MODEL_PATH).absolute()
        logger.info(f"Attempting to load model from: {abs_model_path}")
        logger.info(f"Model path exists: {abs_model_path.exists()}")
        
        # Try loading with explicit file:// URI
        model_path_uri = f"file://{abs_model_path}"
        model = PipelineModel.load(model_path_uri)
        logger.info(f"Model loaded successfully from {MODEL_PATH}")
        return model
    except Exception as e:
        logger.error(f"Failed to load model: {e}", exc_info=True)
        return None

def load_interpretability():
    """Load interpretability data"""
    try:
        with open(INTERPRETABILITY_PATH, 'r') as f:
            data = json.load(f)
        logger.info(f"Interpretability data loaded")
        return data
    except Exception as e:
        logger.error(f"Failed to load interpretability: {e}")
        return None

# ============================================================================
# FLASK APPLICATION
# ============================================================================

app = Flask(__name__)

# Initialize model variables (will be loaded on first request)
model = None
interpretability = None

def ensure_model_loaded():
    """Ensure model is loaded, load if not already loaded"""
    global model, interpretability
    if model is None:
        logger.info("Loading model on first request...")
        model = load_model()
        interpretability = load_interpretability()
    return model is not None

# Try to load model at startup (non-blocking)
try:
    model = load_model()
    interpretability = load_interpretability()
except Exception as e:
    logger.warning(f"Model not loaded at startup: {e}. Will retry on first request.")

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.route('/health', methods=['GET'])
def health():
    """Health check"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction on text"""
    try:
        # Ensure model is loaded
        if not ensure_model_loaded():
            return jsonify({"error": "Model not loaded. Please try again."}), 500
        
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({"error": "Text cannot be empty"}), 400
        
        # Create DataFrame
        df = spark.createDataFrame([(text,)], ["text"])
        
        # Make prediction
        predictions = model.transform(df)
        
        # Extract results
        result = predictions.select("prediction", "probability").collect()[0]
        prediction = int(result.prediction)
        probability = float(result.probability[prediction])
        
        # Get top features
        top_features = []
        if interpretability:
            if prediction == 1:
                top_features = interpretability['top_positive_features'][:5]
            else:
                top_features = interpretability['top_negative_features'][:5]
        
        return jsonify({
            "class": prediction,
            "confidence": probability,
            "top_features": [{"term": t, "weight": w} for t, w in top_features]
        })
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    return jsonify({
        "type": "Spark MLlib",
        "pipeline": "RegexTokenizer → StopWordsRemover → CountVectorizer → IDF → LogisticRegression",
        "accuracy": 0.7917,
        "f1_score": 0.7862,
        "interpretability": "High"
    })

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    logger.info("Starting Spark inference service on port 9000")
    app.run(host='0.0.0.0', port=9000, debug=False)
