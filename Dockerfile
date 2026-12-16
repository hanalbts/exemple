FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    GRADIO_SERVER_NAME=0.0.0.0

# CPU-only PyTorch keeps the image small (no CUDA libraries)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data
COPY models ./models
COPY app.py .

EXPOSE 7860
# Default: start the demo. Override the command to retrain (see docker-compose.yml).
CMD ["python", "app.py"]
