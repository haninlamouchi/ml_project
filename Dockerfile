
FROM python:3.12-slim

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant qu'elles ne changent pas
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Code de l'API et modèle entraîné
COPY app.py model_pipeline.py classifier.joblib ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
