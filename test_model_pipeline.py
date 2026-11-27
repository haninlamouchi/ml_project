"""Tests unitaires de model_pipeline.py."""

from model_pipeline import prepare_data, train_model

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
