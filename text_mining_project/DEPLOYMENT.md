# Deployment Guide - Text Mining Application

## Quick Start with Docker Compose

### Prerequisites

- Docker (version 20.10+)
- Docker Compose (version 1.29+)
- 4GB RAM minimum
- 2GB disk space for models

### Build and Run

```bash
# Navigate to project directory
cd text_mining_project

# Build all services
docker-compose build

# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f api
```

### Access the Application

- **Frontend**: http://localhost
- **API Documentation**: http://localhost:8000/docs
- **Spark UI**: http://localhost:8082
- **Health Check**: http://localhost:8000/health

### Stop Services

```bash
docker-compose down

# Remove volumes
docker-compose down -v
```

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                    User Browser                          │
│                   (http://localhost)                     │
└────────────────────────┬────────────────────────────────┘
                         │
                    HTTP Request
                         │
        ┌────────────────▼────────────────┐
        │    Frontend (Nginx)             │
        │    Port: 80                     │
        │    - HTML/CSS/JS UI             │
        │    - File upload                │
        │    - Results display            │
        └────────────────┬────────────────┘
                         │
                    HTTP Request
                         │
        ┌────────────────▼────────────────┐
        │    API (FastAPI)                │
        │    Port: 8000                   │
        │    - /api/predict               │
        │    - /api/predict-file          │
        │    - /health                    │
        └────────┬──────────────┬─────────┘
                 │              │
        ┌────────▼──────┐  ┌────▼──────────┐
        │ DL Model      │  │ Spark Service │
        │ (PyTorch)     │  │ Port: 9000    │
        │ In-process    │  │ ML Inference  │
        └───────────────┘  └───────────────┘
```

## Service Details

### Frontend Service

**Image**: nginx:alpine
**Port**: 80
**Volumes**: None (static files embedded)
**Environment**: None

Serves the web UI with:
- Text input form
- File upload capability
- Real-time prediction display
- Model comparison visualization

### API Service

**Image**: Python 3.11 + FastAPI
**Port**: 8000
**Volumes**: 
- `/models` (read-only) - ML and DL models
- `/data_uploads` - Temporary file uploads

**Environment Variables**:
- `SPARK_INFER_URL`: Spark inference service URL
- `DL_MODEL_PATH`: Path to DL model
- `ML_MODEL_PATH`: Path to Spark ML pipeline

**Endpoints**:
```
GET  /                    - API info
GET  /health              - Health check
GET  /api/model-info      - Model information
POST /api/predict         - Text prediction
POST /api/predict-file    - File prediction
```

### Spark Service

**Image**: bitnami/spark:3.5.0
**Ports**: 
      - 8082 - Spark UI (mapped from container port 8080)
- 7077 - Spark Master
- 9000 - Inference service

**Volumes**:
- `/opt/models/ml_spark` (read-only) - Spark ML pipeline

**Features**:
- Spark Master for distributed computing
- Inference service on port 9000
- Web UI for monitoring

### Trainer Service (Optional)

**Image**: Python 3.11 + Spark + PyTorch
**Volumes**:
- `/data` - Training data
- `/models` - Output models
- `/notebooks` - Analysis notebooks

**Usage**:
```bash
# Run training with specific profile
docker-compose --profile training run trainer python spark_ml_trainer.py

# Or run DL training
docker-compose --profile training run trainer python dl_trainer_v2.py
```

## Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Spark Configuration
SPARK_MEMORY=2g
SPARK_CORES=2

# Model Paths
DL_MODEL_PATH=/models/dl/model.pt
ML_MODEL_PATH=/models/ml_spark/pipeline_model

# Frontend Configuration
FRONTEND_PORT=80
```

### Docker Compose Overrides

Create `docker-compose.override.yml` for local development:

```yaml
version: '3.8'

services:
  api:
    environment:
      - DEBUG=true
    ports:
      - "8000:8000"
    volumes:
      - ./api:/app

  frontend:
    environment:
      - API_URL=http://localhost:8000
```

## Model Management

### Model Locations

```
models/
├── ml_spark/
│   ├── pipeline_model/          # Spark ML pipeline
│   │   ├── metadata/
│   │   ├── stages/
│   │   └── ...
│   └── interpretability.json    # Feature importance
└── dl/
    ├── model.pt                 # PyTorch model weights
    ├── vocab.pkl                # Vocabulary
    ├── config.json              # Model config
    └── training_history.json    # Training metrics
```

### Updating Models

1. **Retrain locally**:
```bash
python trainer/spark_ml_trainer.py
python trainer/dl_trainer_v2.py
```

2. **Copy models to container**:
```bash
# Models are automatically mounted as read-only volumes
# Update local files and restart services
docker-compose restart api spark
```

3. **Using trainer service**:
```bash
docker-compose --profile training up trainer
```

## Performance Tuning

### API Service

```yaml
api:
  environment:
    - WORKERS=4              # Number of worker processes
    - TIMEOUT=30             # Request timeout
    - KEEPALIVE=5            # Keep-alive timeout
```

### Spark Service

```yaml
spark:
  environment:
    - SPARK_MEMORY=4g        # Executor memory
    - SPARK_CORES=4          # Number of cores
    - SPARK_DRIVER_MEMORY=2g # Driver memory
```

### Frontend Service

```yaml
frontend:
  environment:
    - NGINX_WORKERS=4
    - NGINX_CONNECTIONS=1024
```

## Monitoring and Logging

### View Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f api

# Last 100 lines
docker-compose logs --tail=100 api

# With timestamps
docker-compose logs -f --timestamps api
```

### Health Checks

```bash
# API health
curl http://localhost:8000/health

# Spark UI
curl http://localhost:8082

# Frontend
curl http://localhost
```

### Performance Metrics

**API Metrics** (via FastAPI):
- Request count
- Response times
- Error rates

**Spark Metrics** (via Spark UI):
- Job execution time
- Stage details
- Memory usage

## Troubleshooting

### Models Not Loading

```bash
# Check model files exist
ls -la models/ml_spark/
ls -la models/dl/

# Check permissions
docker-compose exec api ls -la /models

# View API logs
docker-compose logs api | grep -i "model\|error"
```

### API Connection Issues

```bash
# Test API connectivity
docker-compose exec frontend curl http://api:8000/health

# Check network
docker network ls
docker network inspect text_mining_project_appnet
```

### High Memory Usage

```bash
# Check container memory
docker stats

# Reduce Spark memory
docker-compose down
# Edit docker-compose.yml: SPARK_MEMORY=1g
docker-compose up -d
```

### Slow Predictions

```bash
# Check API logs for slow requests
docker-compose logs api | grep "duration"

# Check Spark UI for job details
# Visit http://localhost:8082

# Profile with timing
curl -w "@curl-format.txt" -o /dev/null -s http://localhost:8000/health
```

## Security Considerations

### Production Deployment

1. **Use environment secrets**:
```bash
# Create .env.prod
API_KEY=your-secret-key
SPARK_PASSWORD=secure-password
```

2. **Enable CORS restrictions**:
```python
# In api/main.py
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],
    allow_credentials=True,
)
```

3. **Use reverse proxy** (Nginx/HAProxy):
```nginx
upstream api {
    server api:8000;
}

server {
    listen 443 ssl;
    server_name yourdomain.com;
    
    ssl_certificate /etc/ssl/certs/cert.pem;
    ssl_certificate_key /etc/ssl/private/key.pem;
    
    location /api {
        proxy_pass http://api;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

4. **Restrict model access**:
- Use read-only volumes
- Implement authentication
- Monitor file access

### Network Security

```yaml
networks:
  appnet:
    driver: bridge
    driver_opts:
      com.docker.network.bridge.name: br-appnet
```

## Scaling

### Horizontal Scaling

For multiple API instances:

```yaml
api:
  deploy:
    replicas: 3
    
  load_balancer:
    image: nginx:alpine
    ports:
      - "8000:8000"
    volumes:
      - ./nginx-lb.conf:/etc/nginx/nginx.conf:ro
```

### Vertical Scaling

Increase resource limits:

```yaml
api:
  deploy:
    resources:
      limits:
        cpus: '2'
        memory: 4G
      reservations:
        cpus: '1'
        memory: 2G
```

## Backup and Recovery

### Backup Models

```bash
# Create backup
tar -czf models-backup-$(date +%Y%m%d).tar.gz models/

# Restore from backup
tar -xzf models-backup-20240117.tar.gz
docker-compose restart api spark
```

### Database Backup (if using)

```bash
# Export predictions
docker-compose exec api python -c "from app import db; db.export_predictions('predictions.csv')"

# Backup
cp predictions.csv backups/
```

## Maintenance

### Regular Tasks

```bash
# Weekly: Check logs for errors
docker-compose logs --since 7d | grep ERROR

# Monthly: Update base images
docker-compose pull
docker-compose up -d

# Quarterly: Retrain models
docker-compose --profile training up trainer

# Annually: Full system audit
docker system prune -a
```

### Cleanup

```bash
# Remove unused images
docker image prune -a

# Remove unused volumes
docker volume prune

# Remove unused networks
docker network prune

# Full cleanup (careful!)
docker system prune -a --volumes
```

## Advanced Deployment

### Kubernetes Deployment

Convert Docker Compose to Kubernetes:

```bash
# Install kompose
curl -L https://github.com/kubernetes/kompose/releases/download/v1.28.0/kompose-linux-amd64 -o kompose
chmod +x kompose

# Convert
./kompose convert -f docker-compose.yml -o k8s/

# Deploy
kubectl apply -f k8s/
```

### Cloud Deployment

**AWS ECS**:
```bash
ecs-cli compose -f docker-compose.yml up
```

**Google Cloud Run**:
```bash
gcloud run deploy text-mining-api --source .
```

**Azure Container Instances**:
```bash
az container create -f docker-compose.yml
```

## Support and Documentation

- **API Documentation**: http://localhost:8000/docs
- **Spark UI**: http://localhost:8082
- **Project README**: See README.md
- **Model Details**: See notebooks/02_model_comparison.py

---

**Last Updated**: January 2024
**Version**: 1.0.0
