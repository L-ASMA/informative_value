# API Documentation - Text Mining Application

## Base URL

```
http://localhost:8000
```

## Authentication

Currently, the API does not require authentication. For production deployment, implement API key or OAuth2 authentication.

## Response Format

All responses are in JSON format with the following structure:

```json
{
  "status": "success|error",
  "data": {},
  "message": "Optional message"
}
```

## Endpoints

### 1. Root Endpoint

**GET** `/`

Returns basic API information.

**Response**:
```json
{
  "message": "Text Mining API",
  "version": "1.0.0",
  "endpoints": {
    "predict": "/api/predict",
    "predict_file": "/api/predict-file",
    "health": "/health"
  }
}
```

### 2. Health Check

**GET** `/health`

Check API and model status.

**Response**:
```json
{
  "status": "healthy",
  "models": {
    "dl": "loaded",
    "ml": "loaded"
  }
}
```

**Status Codes**:
- `200`: Healthy
- `503`: Service Unavailable

### 3. Model Information

**GET** `/api/model-info`

Get detailed information about both models.

**Response**:
```json
{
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
```

### 4. Text Prediction

**POST** `/api/predict`

Classify text as "informative" or "empty/hollow" using both ML and DL models.

**Request**:
```json
{
  "text": "Your text to classify here"
}
```

**Request Parameters**:
| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| text | string | Yes | Text to classify (max 5000 characters) |

**Response**:
```json
{
  "text": "Your text to classify here",
  "ml_prediction": {
    "class_label": 1,
    "confidence": 0.92,
    "top_features": [
      {
        "term": "important",
        "weight": 0.45
      },
      {
        "term": "analysis",
        "weight": 0.38
      }
    ]
  },
  "dl_prediction": {
    "class_label": 1,
    "confidence": 0.88
  },
  "model_agreement": true
}
```

**Response Fields**:
| Field | Type | Description |
|-------|------|-------------|
| text | string | Input text (truncated if >100 chars) |
| ml_prediction.class_label | int | 0=Empty, 1=Informative |
| ml_prediction.confidence | float | Prediction confidence (0-1) |
| ml_prediction.top_features | array | Top 5 influential features |
| dl_prediction.class_label | int | 0=Empty, 1=Informative |
| dl_prediction.confidence | float | Prediction confidence (0-1) |
| model_agreement | boolean | Whether both models agree |

**Status Codes**:
- `200`: Success
- `400`: Bad Request (empty text, too long)
- `500`: Internal Server Error

**Example cURL**:
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This is an informative text about machine learning and artificial intelligence."}'
```

**Example Python**:
```python
import requests

url = "http://localhost:8000/api/predict"
payload = {"text": "Your text here"}
response = requests.post(url, json=payload)
print(response.json())
```

### 5. File Prediction

**POST** `/api/predict-file`

Classify text from an uploaded file.

**Request**:
- Content-Type: `multipart/form-data`
- File field: `file`
- Supported formats: `.txt`, `.pdf` (planned), `.docx` (planned)

**Response**:
Same as `/api/predict` endpoint

**Status Codes**:
- `200`: Success
- `400`: Bad Request (unsupported format)
- `413`: Payload Too Large
- `500`: Internal Server Error

**Example cURL**:
```bash
curl -X POST http://localhost:8000/api/predict-file \
  -F "file=@document.txt"
```

**Example Python**:
```python
import requests

url = "http://localhost:8000/api/predict-file"
with open("document.txt", "rb") as f:
    files = {"file": f}
    response = requests.post(url, files=files)
print(response.json())
```

## Error Handling

### Error Response Format

```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Errors

| Status | Error | Solution |
|--------|-------|----------|
| 400 | Text cannot be empty | Provide non-empty text |
| 400 | Text too long (max 5000 characters) | Reduce text length |
| 400 | Unsupported file format | Use .txt files |
| 500 | DL model prediction failed | Check model loading |
| 500 | Prediction failed | Check server logs |
| 503 | Service Unavailable | Wait for service to start |

## Rate Limiting

Currently, no rate limiting is implemented. For production, consider implementing:

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/api/predict")
@limiter.limit("100/minute")
async def predict(request: PredictionRequest):
    ...
```

## Pagination

Not applicable for this API.

## Versioning

Current API version: `1.0.0`

Future versions will be available at:
- `/v2/api/predict`
- `/v2/api/predict-file`

## Usage Examples

### Example 1: Basic Text Classification

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The implementation of machine learning algorithms requires careful consideration of data quality, model selection, and hyperparameter tuning."
  }'
```

**Response**:
```json
{
  "text": "The implementation of machine learning algorithms...",
  "ml_prediction": {
    "class_label": 1,
    "confidence": 0.95,
    "top_features": [
      {"term": "machine", "weight": 0.52},
      {"term": "learning", "weight": 0.48}
    ]
  },
  "dl_prediction": {
    "class_label": 1,
    "confidence": 0.97
  },
  "model_agreement": true
}
```

### Example 2: Empty Text Classification

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Yeah, okay, whatever."
  }'
```

**Response**:
```json
{
  "text": "Yeah, okay, whatever.",
  "ml_prediction": {
    "class_label": 0,
    "confidence": 0.88,
    "top_features": [
      {"term": "yeah", "weight": -0.42},
      {"term": "okay", "weight": -0.35}
    ]
  },
  "dl_prediction": {
    "class_label": 0,
    "confidence": 0.92
  },
  "model_agreement": true
}
```

### Example 3: Model Disagreement

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Good stuff, really important analysis here."
  }'
```

**Response**:
```json
{
  "text": "Good stuff, really important analysis here.",
  "ml_prediction": {
    "class_label": 0,
    "confidence": 0.65,
    "top_features": [
      {"term": "good", "weight": -0.15},
      {"term": "stuff", "weight": -0.12}
    ]
  },
  "dl_prediction": {
    "class_label": 1,
    "confidence": 0.72
  },
  "model_agreement": false
}
```

## Performance Considerations

### Response Times

- **Average prediction time**: 50-200ms
- **File upload processing**: 100-500ms
- **Model loading**: 2-5 seconds (on startup)

### Optimization Tips

1. **Batch requests**: Group multiple predictions
2. **Cache results**: Store predictions for identical texts
3. **Use DL model**: Generally faster than ML for inference
4. **Reduce text length**: Shorter texts process faster

## Monitoring and Debugging

### Enable Debug Mode

Set environment variable:
```bash
DEBUG=true
```

### View Request/Response Logs

```bash
docker-compose logs -f api | grep "POST\|GET"
```

### Performance Profiling

```python
import time
import requests

start = time.time()
response = requests.post("http://localhost:8000/api/predict", 
                        json={"text": "Your text"})
duration = time.time() - start
print(f"Request took {duration:.3f} seconds")
```

## Webhook Integration (Future)

Planned feature for asynchronous predictions:

```json
{
  "text": "Your text here",
  "webhook_url": "https://your-domain.com/callback",
  "callback_id": "unique-id-123"
}
```

## GraphQL API (Future)

Planned GraphQL endpoint for more flexible queries:

```graphql
query {
  predict(text: "Your text") {
    mlPrediction {
      classLabel
      confidence
      topFeatures {
        term
        weight
      }
    }
    dlPrediction {
      classLabel
      confidence
    }
    modelAgreement
  }
}
```

## Support

For API issues or questions:
1. Check the logs: `docker-compose logs api`
2. Verify models are loaded: `curl http://localhost:8000/health`
3. Review this documentation
4. Check the main README.md

---

**Last Updated**: January 2024
**API Version**: 1.0.0
**Status**: Stable
