FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# HF Spaces mounts the repo at /app — models/ and app/ come from the repo itself
COPY app/ /app/app/
COPY models/ /app/models/

ENV MODEL_DIR=/app/models
ENV HF_HOME=/app/.cache
ENV TRANSFORMERS_CACHE=/app/.cache

# HF Docker Spaces expect the app to listen on port 7860
EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
