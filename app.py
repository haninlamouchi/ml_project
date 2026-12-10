"""API REST FastAPI exposant la fonction predict() du modèle de churn."""

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model, predict

MODEL_PATH = os.getenv("MODEL_PATH", "classifier.joblib")

app = FastAPI(title="API Prédiction Churn", version="1.0")

try:
    model = load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
except FileNotFoundError:
    model = None
    print(f"Modèle introuvable : {MODEL_PATH} (lance d'abord l'entraînement)")


class Customer(BaseModel):
    """Caractéristiques d'un client."""

    CreditScore: int = Field(..., examples=[850])
    Gender: int = Field(..., description="0 = Female, 1 = Male", examples=[0])
    Age: int = Field(..., examples=[43])
    Tenure: int = Field(..., examples=[2])
    Balance: float = Field(..., examples=[125510.82])
    NumOfProducts: int = Field(..., examples=[1])
    HasCrCard: int = Field(..., examples=[1])
    IsActiveMember: int = Field(..., examples=[1])
    EstimatedSalary: float = Field(..., examples=[79084.10])


@app.get("/")
def home():
    """Vérifie que l'API fonctionne."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_route(customer: Customer):
    """Prédit si le client part (1) ou reste (0).

    Args:
        customer: caractéristiques du client.

    Returns:
        dict: {"prediction": 0 ou 1}

    Raises:
        HTTPException: 503 si le modèle n'est pas chargé, 400 si l'entrée
            est invalide, 500 pour toute autre erreur.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        return {"prediction": predict(model, customer.model_dump())}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
