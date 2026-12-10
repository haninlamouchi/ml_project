"""Fonctions modulaires du pipeline ML (prédiction du churn)."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
TARGET = "Exited"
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


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge le CSV, le prétraite et renvoie les jeux train/test.

    Étapes (identiques au notebook) :
      - suppression des colonnes inutiles,
      - encodage de 'Gender' avec LabelEncoder,
      - séparation X / y puis train/test split.

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test.
        random_state (int): graine aléatoire du split.

    Returns:
        tuple: x_train, x_test, y_train, y_test
    """
    df = pd.read_csv(csv_path)

    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' introuvable dans {csv_path}")

    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier et renvoie le modèle."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle, affiche les métriques et renvoie l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy score : {accuracy * 100:.2f} %")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("Rapport de classification :")
    print(classification_report(y_test, y_pred))
    return accuracy


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    return joblib.load(path)


def predict(model, features):
    """Prédit si un client part (1) ou reste (0).

    Args:
        model: modèle entraîné.
        features (dict): valeurs des 9 caractéristiques du client
            (Gender : 0 = Female, 1 = Male).

    Returns:
        int: 1 si le client part, 0 sinon.

    Raises:
        ValueError: si une caractéristique est manquante.
    """
    missing = [name for name in FEATURES if name not in features]
    if missing:
        raise ValueError(f"Caractéristiques manquantes : {missing}")
    row = pd.DataFrame([[features[name] for name in FEATURES]], columns=FEATURES)
    return int(model.predict(row)[0])
