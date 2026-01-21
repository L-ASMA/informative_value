# Text Mining – Informational Value Detection (ML vs DL)

A comprehensive NLP pipeline comparing classical Machine Learning and Deep Learning approaches for binary text classification ("informative" vs "empty/hollow"), deployed as a containerized web application.

## Project Overview

This project implements a complete text mining pipeline with the following components:

- **ML Baseline**: Spark MLlib pipeline with TF-IDF vectorization and Logistic Regression
- **Deep Learning**: PyTorch/TensorFlow model with embeddings and BiLSTM/MLP
- **Backend API**: FastAPI service orchestrating predictions from both models
- **Frontend**: React web application for text input and results visualization
- **Deployment**: Docker Compose for containerized deployment

## Architecture

### Services

1. **Frontend** (Port 80): React-based UI for text input and results display
2. **API** (Port 8000): FastAPI backend for orchestration
3. **Spark** (Port 8082, 7077, 9000): Spark cluster for ML model inference
4. **Trainer** (Optional): Separate service for model training

### Data Flow

```
User Input (Text/File)
    ↓
Frontend (React)
    ↓
API (FastAPI)
    ├→ Extract text (if file)
    ├→ ML Prediction (Spark)
    ├→ DL Prediction (PyTorch/TF)
    └→ Return JSON with predictions + explanations
    ↓
Frontend (Display Results)
```

## Project Structure

```
text_mining_project/
├── frontend/              # React web application
├── api/                   # FastAPI backend
├── spark/                 # Spark cluster configuration
├── trainer/               # Training pipeline (optional)
├── data/                  # Training data and corpus
├── models/
│   ├── ml_spark/         # Exported Spark ML pipeline
│   └── dl/               # Exported DL model (PyTorch/TF)
├── notebooks/            # Jupyter notebooks for exploration
├── docker-compose.yml    # Docker Compose configuration
└── README.md            # This file
```

## Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.8+
- Node.js 16+ (for frontend development)

### Build and Run

```bash
docker-compose up --build
```

Access the application at `http://localhost`

### Development

For local development without Docker:

```bash
# Install dependencies
pip install -r api/requirements.txt
npm install --prefix frontend

# Run API
uvicorn api.main:app --reload --port 8000

# Run frontend (in another terminal)
npm start --prefix frontend
```

## Pipeline Details

### ML Pipeline (Spark MLlib)

The Spark ML pipeline follows this sequence:

1. **RegexTokenizer**: Tokenize text into words
2. **StopWordsRemover**: Remove French stop words
3. **CountVectorizer**: Convert tokens to feature vectors
4. **IDF**: Apply Inverse Document Frequency weighting
5. **LogisticRegression**: Binary classification with probability scores

**Features**:
- Interpretable: Direct access to vocabulary and coefficients
- Scalable: Leverages Spark distributed computing
- Exportable: Saved as PipelineModel for serving

### Deep Learning Model

The DL model architecture:

1. **Embedding Layer**: Convert token IDs to dense vectors
2. **BiLSTM/MLP**: Learn sequential patterns or dense representations
3. **Output Layer**: Binary classification with sigmoid activation

**Features**:
- Captures semantic relationships
- Learns non-linear patterns
- Flexible architecture (BiLSTM, MLP, or hybrid)

## Evaluation Metrics

Both models are evaluated on:

- **Accuracy**: Overall correctness
- **Precision**: False positive rate
- **Recall**: False negative rate
- **F1-Score**: Harmonic mean of precision and recall

## Model Comparison

| Aspect | ML (Spark) | DL (PyTorch/TF) |
|--------|-----------|-----------------|
| Interpretability | High (feature coefficients) | Lower (black box) |
| Training Speed | Fast | Slower |
| Inference Speed | Very Fast | Fast |
| Data Requirements | Low | High |
| Performance | Baseline | Often Better |

## Deployment

### Docker Compose Services

```yaml
services:
  frontend:
    build: ./frontend
    ports: ["80:80"]
    
  api:
    build: ./api
    ports: ["8000:8000"]
    volumes: ["./models:/models:ro"]
    
  spark:
    build: ./spark
    ports: ["8080:8080", "7077:7077", "9000:9000"]
    
  trainer:  # Optional
    build: ./trainer
```

### Environment Variables

- `SPARK_INFER_URL`: Spark inference service URL
- `DL_MODEL_PATH`: Path to DL model file
- `ML_MODEL_PATH`: Path to Spark ML pipeline

## API Endpoints

### Predict Text

```
POST /api/predict
Content-Type: application/json

{
  "text": "Your text here"
}

Response:
{
  "ml_prediction": {
    "class": 1,
    "confidence": 0.92,
    "top_features": [
      {"term": "important", "weight": 0.45},
      {"term": "analysis", "weight": 0.38}
    ]
  },
  "dl_prediction": {
    "class": 1,
    "confidence": 0.88
  }
}
```

### Predict File

```
POST /api/predict-file
Content-Type: multipart/form-data

file: <file.txt|file.pdf|file.docx>

Response: Same as /api/predict
```

## Training

### Prepare Data

Place your training data in `data/` directory with the following format:

```csv
text,label
"Article text here",1
"Empty text",0
```

### Run Training

```bash
# Using Docker
docker-compose run trainer python train.py

# Or locally
python trainer/train.py
```

## Model Serving

### ML Model (Spark)

The Spark container runs an inference service on port 9000 that accepts text and returns predictions.

### DL Model

The DL model is loaded in the API container for inference.

## Monitoring

Access Spark UI at `http://localhost:8082` to monitor:
- Job execution
- Stage details
- Task execution times
- Memory usage

## Contributing

1. Create a feature branch
2. Make your changes
3. Submit a pull request

## License

MIT License - See LICENSE file for details

## Support

For issues and questions, please open an issue on GitHub.

---

**Last Updated**: January 2026
**Status**: In Development
