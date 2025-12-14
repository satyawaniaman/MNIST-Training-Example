# Use Python slim image which supports both AMD64 and ARM64 architectures
# Optimized for Auralis Cloud compute jobs
FROM python:3.10-slim

LABEL maintainer="Auralis Cloud Demo"
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3-tk \
        libhdf5-dev \
        pkg-config && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

# Install Python packages - TensorFlow will install the correct version for the architecture
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        tensorflow \
        keras \
        pillow

# Copy project code
COPY . /app

WORKDIR /app

# Create output directory for Auralis Cloud to collect results
# All outputs (models, logs, results) will be saved here
RUN mkdir -p /app/output

# Run the training script
CMD ["python3", "mnist-learning/train.py"]
