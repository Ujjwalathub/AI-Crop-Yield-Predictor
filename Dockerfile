FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy and install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY crop_yield.csv .
COPY crop-yield-frontend ./crop-yield-frontend

# Create directories
RUN mkdir -p /app/model_cache /app/uploads

# Set environment variables
ENV PYTHONUNBUFFERED=1

# Expose port
EXPOSE 7860

# Run the app
CMD ["python", "app.py"]