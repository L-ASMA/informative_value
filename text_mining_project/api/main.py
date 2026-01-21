"""
FastAPI Backend for Text Mining Application
Orchestrates predictions from ML and DL models
"""

import os
import re
import json
import pickle
import logging
from typing import Optional
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_DIR = Path("/models")
ML_MODEL_PATH = MODEL_DIR / "ml_spark" / "pipeline_model"
DL_MODEL_PATH = MODEL_DIR / "dl" / "model.pt"
DL_VOCAB_PATH = MODEL_DIR / "dl" / "vocab.pkl"
DL_CONFIG_PATH = MODEL_DIR / "dl" / "config.json"
ML_INTERPRETABILITY_PATH = MODEL_DIR / "ml_spark" / "interpretability.json"

# ============================================================================
# MODELS
# ============================================================================

class PredictionRequest(BaseModel):
    text: str

class MLPrediction(BaseModel):
    class_label: int
    confidence: float
    top_features: list

class DLPrediction(BaseModel):
    class_label: int
    confidence: float

class PredictionResponse(BaseModel):
    text: str
    ml_prediction: MLPrediction
    dl_prediction: DLPrediction
    model_agreement: bool

# ============================================================================
# DL MODEL DEFINITION
# ============================================================================

class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout):
        super(TextClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.bilstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        
        # Attention-like mechanism
        self.attention = nn.Linear(hidden_dim * 2, 1)
        
        # Dense layers
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 1)
        
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)
        
        lstm_out, (hidden, cell) = self.bilstm(embedded)
        
        attn_weights = self.attention(lstm_out)
        attn_weights = torch.softmax(attn_weights, dim=1)
        
        context = (lstm_out * attn_weights).sum(dim=1)
        last_output = lstm_out[:, -1, :]
        combined = context + last_output
        
        x = self.dropout(combined)
        x = self.relu(self.fc1(x))
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.bn2(x)
        x = self.dropout(x)
        x = self.sigmoid(self.fc3(x))
        
        return x.squeeze()

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_dl_model():
    """Load Deep Learning model"""
    try:
        # Load config
        with open(DL_CONFIG_PATH, 'r') as f:
            config = json.load(f)
        
        # Load vocabulary
        with open(DL_VOCAB_PATH, 'rb') as f:
            vocab = pickle.load(f)
        
        # Create model
        model = TextClassifier(
            vocab_size=len(vocab),
            embedding_dim=config['embedding_dim'],
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        )
        
        # Load weights
        model.load_state_dict(torch.load(DL_MODEL_PATH, map_location='cpu'))
        model.eval()
        
        logger.info("DL model loaded successfully")
        return model, vocab, config
    except Exception as e:
        logger.error(f"Failed to load DL model: {e}")
        return None, None, None

def load_ml_interpretability():
    """Load ML model interpretability data"""
    try:
        with open(ML_INTERPRETABILITY_PATH, 'r') as f:
            data = json.load(f)
        logger.info("ML interpretability data loaded successfully")
        return data
    except Exception as e:
        logger.error(f"Failed to load ML interpretability: {e}")
        return None

# ============================================================================
# PREPROCESSING
# ============================================================================

def preprocess_text(text):
    """Preprocess text"""
    text = text.lower()
    text = re.sub(r"[^a-zàâäéèêëïîôöùûüœæçñ\s]", "", text)
    tokens = text.split()
    return tokens

def text_to_dl_input(text, vocab, max_seq_length):
    """Convert text to DL model input"""
    tokens = preprocess_text(text)
    
    # Convert to indices
    indices = []
    for token in tokens:
        if token in vocab:
            indices.append(vocab[token])
        else:
            indices.append(vocab.get('<UNK>', 1))
    
    # Pad or truncate
    if len(indices) < max_seq_length:
        indices = indices + [vocab['<PAD>']] * (max_seq_length - len(indices))
    else:
        indices = indices[:max_seq_length]
    
    return torch.tensor(indices, dtype=torch.long).unsqueeze(0)

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_dl(text, model, vocab, config):
    """Make DL prediction"""
    try:
        with torch.no_grad():
            input_tensor = text_to_dl_input(text, vocab, config['max_seq_length'])
            output = model(input_tensor)
            confidence = float(output.item())
            class_label = 1 if confidence > 0.5 else 0
        
        return {
            'class_label': class_label,
            'confidence': confidence
        }
    except Exception as e:
        logger.error(f"DL prediction error: {e}")
        return None

def predict_ml_mock(text):
    """Mock ML prediction (Spark inference would be called here)"""
    # This is a mock implementation
    # In production, this would call the Spark inference service
    
    # Simple heuristic for demonstration
    tokens = preprocess_text(text)
    text_lower = text.lower()
    
    # Informative indicators
    informative_keywords = ['organisations', 'gestion', 'efficace', 'analyse', 'données', 'améliore']
    # Empty indicators
    empty_keywords = ['ouais', 'mouais', 'rien', 'bon', 'euh', 'bah']
    
    informative_score = sum(1 for kw in informative_keywords if kw in text_lower)
    empty_score = sum(1 for kw in empty_keywords if kw in text_lower)
    
    # Calculate confidence
    total_score = informative_score + empty_score
    if total_score == 0:
        # Use text length as heuristic
        confidence = min(1.0, len(tokens) / 50.0)
        class_label = 1 if confidence > 0.5 else 0
    else:
        confidence = informative_score / total_score
        class_label = 1 if confidence > 0.5 else 0
    
    # Get top features (mock)
    top_features = [
        {"term": "organisations", "weight": 0.4371},
        {"term": "doivent", "weight": 0.2653},
        {"term": "efficace", "weight": 0.2536},
    ]
    
    return {
        'class_label': class_label,
        'confidence': float(confidence),
        'top_features': top_features
    }

# ============================================================================
# FASTAPI APPLICATION
# ============================================================================

app = FastAPI(
    title="Text Mining API",
    description="ML vs DL text classification API",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models at startup
dl_model = None
dl_vocab = None
dl_config = None
ml_interpretability = None

@app.on_event("startup")
async def startup_event():
    global dl_model, dl_vocab, dl_config, ml_interpretability
    
    logger.info("Loading models...")
    dl_model, dl_vocab, dl_config = load_dl_model()
    ml_interpretability = load_ml_interpretability()
    
    if dl_model is None:
        logger.warning("DL model failed to load")
    if ml_interpretability is None:
        logger.warning("ML interpretability data failed to load")

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Text Mining API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/api/predict",
            "predict_file": "/api/predict-file",
            "health": "/health"
        }
    }

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models": {
            "dl": "loaded" if dl_model is not None else "failed",
            "ml": "loaded" if ml_interpretability is not None else "failed"
        }
    }

@app.post("/api/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Predict text class using both ML and DL models"""
    
    text = request.text.strip()
    
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    if len(text) > 5000:
        raise HTTPException(status_code=400, detail="Text too long (max 5000 characters)")
    
    try:
        # DL prediction
        dl_pred = None
        if dl_model is not None:
            dl_pred = predict_dl(text, dl_model, dl_vocab, dl_config)
        
        if dl_pred is None:
            raise HTTPException(status_code=500, detail="DL model prediction failed")
        
        # ML prediction (mock for now)
        ml_pred = predict_ml_mock(text)
        
        # Check model agreement
        model_agreement = dl_pred['class_label'] == ml_pred['class_label']
        
        return PredictionResponse(
            text=text[:100] + "..." if len(text) > 100 else text,
            ml_prediction=MLPrediction(**ml_pred),
            dl_prediction=DLPrediction(**dl_pred),
            model_agreement=model_agreement
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

@app.post("/api/predict-file", response_model=PredictionResponse)
async def predict_file(file: UploadFile = File(...)):
    """Predict text class from uploaded file"""
    
    try:
        # Read file
        content = await file.read()
        
        # Decode text
        if file.filename.endswith('.txt'):
            text = content.decode('utf-8')
        elif file.filename.endswith('.pdf'):
            # Simple PDF text extraction (would need pypdf2 or similar)
            raise HTTPException(status_code=400, detail="PDF support not yet implemented")
        elif file.filename.endswith('.docx'):
            # DOCX extraction (would need python-docx)
            raise HTTPException(status_code=400, detail="DOCX support not yet implemented")
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
        
        # Make prediction
        request = PredictionRequest(text=text)
        return await predict(request)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File prediction error: {e}")
        raise HTTPException(status_code=500, detail="File prediction failed")

@app.get("/api/model-info")
async def model_info():
    """Get model information"""
    return {
        "ml_model": {
            "type": "Spark MLlib",
            "pipeline": "RegexTokenizer → StopWordsRemover → CountVectorizer → IDF → LogisticRegression",
            "accuracy": 0.7917,
            "f1_score": 0.7862,
            "interpretability": "High (feature coefficients available)"
        },
        "dl_model": {
            "type": "PyTorch",
            "architecture": "Embedding + BiLSTM + Attention + MLP",
            "accuracy": 0.9333,
            "f1_score": 0.9286,
            "interpretability": "Lower (black box)"
        }
    }

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
