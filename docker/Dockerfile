FROM python:3.11-slim
LABEL maintainer="Mandeep Sharma" \
      description="FraudShield Financial Corp — AI Card Fraud Detection v2.0" \
      copyright="Copyright © 2026 Mandeep Sharma"

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python3 ml/pipelines/train.py

EXPOSE 5002
ENV PORT=5002 \
    SECRET_KEY=change-me-in-production \
    PYTHONDONTWRITEBYTECODE=1

CMD ["gunicorn","--bind","0.0.0.0:5002","--workers","2","--timeout","120","backend.app:app"]
