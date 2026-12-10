#!/bin/bash
t() { d="$1"; shift; if "$@" >/dev/null 2>&1; then echo "✅ $d"; else echo "❌ $d"; fi; }

echo "== Système =="
t "Ubuntu 24.04" grep -q "24.04" /etc/os-release
t "Venv activé" test -n "$VIRTUAL_ENV"
t "Python 3" python3 --version
t "pip" pip --version

echo "== Paquets Python =="
for p in numpy pandas sklearn matplotlib mlflow fastapi uvicorn joblib prefect black flake8 bandit pytest; do
  t "$p" python -c "import $p"
done
t "jupyter" jupyter --version

echo "== Outils =="
t "Git installé" git --version
t "Git configuré (nom)" test -n "$(git config --global user.name)"
t "Docker installé" docker --version
t "Docker sans sudo" docker ps
t "Docker Compose" docker compose version

echo "== Fichiers du projet =="
for f in Churn_Modelling.csv model_pipeline.py main.py test_model_pipeline.py pipeline_prefect.py deploiement_prefect.py app.py classifier.joblib requirements.txt requirements-api.txt Dockerfile .dockerignore .gitignore; do
  t "$f" test -f "$f"
done

echo "== Projet Git =="
t "Dépôt Git initialisé" test -d .git
t "Dépôt GitHub relié" git remote get-url origin
