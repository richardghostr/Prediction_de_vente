FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app

# libgomp1 : runtime OpenMP requis par LightGBM / XGBoost
RUN apt-get update -y \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

COPY configs ./configs
COPY src ./src
COPY data/raw/sales ./data/raw/sales

EXPOSE 8000 8501
CMD ["uvicorn", "src.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
