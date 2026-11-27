import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML modulaire - Churn")
    parser.add_argument(
        "--step",
        choices=["prepare", "train", "evaluate", "all"],
        default="all",
        help="Étape à exécuter (défaut : all)",
    )
    parser.add_argument("--data", default=DATA_PATH, help="Chemin du CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="Chemin du modèle")
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data(args.data)
    print(f"Données préparées : {len(x_train)} train / {len(x_test)} test")

    if args.step == "prepare":
        return

    if args.step in ("train", "all"):
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.step in ("evaluate", "all"):
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
