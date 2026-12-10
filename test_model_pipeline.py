"""Tests unitaires de model_pipeline.py."""

import pytest

from model_pipeline import predict, prepare_data, train_model

DATA_PATH = "Churn_Modelling.csv"


def test_prepare_data_shapes():
    """Le split doit donner 80 % / 20 % et supprimer les colonnes inutiles."""
    x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert len(x_train) > len(x_test)
    assert "Surname" not in x_train.columns
    assert "Exited" not in x_train.columns


def test_train_model_predicts_binary():
    """Le modèle entraîné doit prédire uniquement 0 ou 1."""
    x_train, x_test, y_train, _ = prepare_data(DATA_PATH)
    model = train_model(x_train, y_train, n_estimators=10)
    assert set(model.predict(x_test)) <= {0, 1}


CLIENT = {
    "CreditScore": 850,
    "Gender": 0,
    "Age": 43,
    "Tenure": 2,
    "Balance": 125510.82,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 79084.10,
}


def test_predict_returns_binary_and_validates_input():
    """predict renvoie 0/1 et refuse un client incomplet."""
    x_train, _, y_train, _ = prepare_data(DATA_PATH)
    model = train_model(x_train, y_train, n_estimators=10)
    assert predict(model, CLIENT) in (0, 1)
    with pytest.raises(ValueError):
        predict(model, {"Age": 30})
