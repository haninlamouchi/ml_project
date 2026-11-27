"""Pipeline Prefect : orchestre les étapes du projet ML (churn)."""

import argparse
import subprocess  # nosec B404
import sys

import pandas as pd
from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
# On ne vise que nos fichiers (sinon l'analyse scanne aussi le venv)
CODE_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
    "test_model_pipeline.py",
]
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def run_command(command):
    """Exécute une commande système et lève une erreur si elle échoue."""
    print(f"$ {' '.join(command)}")
    subprocess.run(command, check=True)  # nosec B603


# ----------------------------- TASKS : code ------------------------------
@task(name="Installer les dépendances")
def install_dependencies():
    """Installe les paquets listés dans requirements.txt."""
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    """Formate le code avec black."""
    run_command([sys.executable, "-m", "black", *CODE_FILES])


@task(name="Qualité du code")
def check_quality():
    """Vérifie le style et la qualité avec flake8."""
    run_command([sys.executable, "-m", "flake8", "--max-line-length=88", *CODE_FILES])


@task(name="Sécurité du code")
def check_security():
    """Analyse les failles de sécurité avec bandit."""
    run_command([sys.executable, "-m", "bandit", "-q", *CODE_FILES[:3]])


@task(name="Tests unitaires")
def run_tests():
    """Exécute les tests unitaires avec pytest."""
    run_command([sys.executable, "-m", "pytest", "-q", "test_model_pipeline.py"])


# ----------------------------- TASKS : ML --------------------------------
@task(name="Préparation des données")
def prepare_task():
    """Charge et prétraite les données."""
    return prepare_data(DATA_PATH)


@task(name="Entraînement du modèle")
def train_task(x_train, y_train):
    """Entraîne le modèle."""
    return train_model(x_train, y_train)


@task(name="Sauvegarde du modèle")
def save_task(model):
    """Sauvegarde le modèle sur le disque."""
    save_model(model, MODEL_PATH)


@task(name="Chargement du modèle")
def load_task():
    """Charge le modèle sauvegardé."""
    return load_model(MODEL_PATH)


@task(name="Évaluation du modèle")
def evaluate_task(model, x_test, y_test):
    """Évalue le modèle sur le jeu de test."""
    return evaluate_model(model, x_test, y_test)


@task(name="Prédiction")
def predict_task(model):
    """Prédit le départ d'un client exemple (celui du notebook)."""
    client = pd.DataFrame(
        [[850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]], columns=FEATURES
    )
    result = int(model.predict(client)[0])
    print(f"Prédiction : {'le client part' if result else 'le client reste'}")
    return result


# ----------------------------- FLOWS -------------------------------------
@flow(name="install")
def install_flow():
    """Flow : installation des dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Flow : formatage, qualité, sécurité et tests."""
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    """Flow : préparation des données et entraînement."""
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Flow : chargement du modèle, évaluation et prédiction."""
    _, x_test, _, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, x_test, y_test)
    predict_task(model)


@flow(name="all")
def all_flow():
    """Flow complet : code -> données -> entraînement -> évaluation."""
    code_flow()
    x_train, x_test, y_train, y_test = prepare_task()
    model = train_task(x_train, y_train)
    save_task(model)
    evaluate_task(model, x_test, y_test)
    predict_task(model)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "all": all_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
