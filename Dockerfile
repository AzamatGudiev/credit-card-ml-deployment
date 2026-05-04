FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY models/model_v1.pkl ./models/model_v1.pkl
COPY models/model_v2.pkl ./models/model_v2.pkl

EXPOSE 5000

ENV AB_RATIO=0.5

CMD ["python", "-m", "gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app.api:app"]
