FROM apache/spark:3.5.8-scala2.12-java17-python3-ubuntu

# Install Python dependencies
USER root
RUN pip3 install --no-cache-dir flask pyspark==3.5.8 numpy

# Copy inference service
COPY inference_service.py /opt/inference_service.py

# Set proper permissions
RUN chmod +x /opt/inference_service.py

# Expose port for inference service
EXPOSE 9000

# Start inference service
CMD ["python3", "/opt/inference_service.py"]
