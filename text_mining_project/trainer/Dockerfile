FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    openjdk-11-jdk \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    pyspark==3.5.0 \
    pandas \
    scikit-learn \
    torch \
    matplotlib \
    seaborn

# Copy training scripts
COPY spark_ml_trainer.py .
COPY dl_trainer_v2.py .

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Default command
CMD ["python", "spark_ml_trainer.py"]
