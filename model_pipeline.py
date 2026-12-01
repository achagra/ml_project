"""
model_pipeline.py
Pipeline modulaire pour la classification de réadmission (diabetic_data.csv)
Avec suivi des expériences MLflow (Atelier 5).
"""

import os
from pathlib import Path
import warnings

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ==========================================
# CONFIGURATION MLFLOW
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{BASE_DIR / 'mlflow.db'}"
)
MLFLOW_EXPERIMENT = "diabetes_readmission"
MLFLOW_MODEL_NAME = "diabetes_readmission_model"

# Run MLflow courant (partagé entre entraînement, sauvegarde, évaluation)
_STATE = {"run_id": None, "version": "v1"}


def setup_mlflow():
    """Configure MLflow : backend SQLite + expérience nommée."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    if client.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(
            MLFLOW_EXPERIMENT,
            artifact_location=(BASE_DIR / "mlartifacts").as_uri(),
        )
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def _open_run(run_name: str, new: bool = False):
    """Ouvre un nouveau run, ou reprend le run courant s'il existe."""
    setup_mlflow()
    if _STATE["run_id"] and not new:
        return mlflow.start_run(run_id=_STATE["run_id"])
    run = mlflow.start_run(run_name=run_name)
    _STATE["run_id"] = run.info.run_id
    return run


# ==========================================
# PRÉPARATION DES DONNÉES
# ==========================================


def prepare_data(
    file_path: str = "diabetic_data.csv",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Charge et prétraite les données.

    Returns:
        X_train, X_test, y_train, y_test, preprocessor, feature_names
    """
    df = pd.read_csv(file_path, na_values=["?"], keep_default_na=False)
    print(f"Dimensions initiales : {df.shape}")

    drop_cols = [
        "encounter_id",
        "patient_nbr",
        "weight",
        "payer_code",
        "medical_specialty",
        "examide",
        "citoglipton",
    ]
    df = df.drop(
        columns=[c for c in drop_cols if c in df.columns],
        errors="ignore",
    )

    # Cible binaire : readmitted -> 1 si <30 ou >30, 0 sinon (NO)
    df["readmitted"] = df["readmitted"].apply(lambda x: 0 if x == "NO" else 1)

    X = df.drop(columns=["readmitted"])
    y = df["readmitted"]

    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    cat_feature_names = preprocessor.named_transformers_["cat"].get_feature_names_out(
        categorical_cols
    )
    feature_names = numerical_cols + list(cat_feature_names)

    print(f"X_train shape après prétraitement : {X_train_processed.shape}")
    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor,
        feature_names,
    )


# ==========================================
# ENTRAÎNEMENT (avec MLflow)
# ==========================================


def train_model(
    X_train,
    y_train,
    version: str = "v1",
    params: dict | None = None,
    random_state: int = 42,
):
    """
    Entraîne un modèle XGBoost et le suit avec MLflow
    (hyperparamètres + modèle enregistré).
    """
    _STATE["version"] = version

    if params is None:
        if version == "v1":
            params = {
                "n_estimators": 200,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "random_state": random_state,
            }
        else:
            params = {
                "n_estimators": 350,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "random_state": random_state,
            }

    with _open_run(f"training_{version}", new=True):
        mlflow.set_tag("version", version)
        mlflow.log_param("version", version)
        mlflow.log_params(params)
        mlflow.log_param("n_train_rows", X_train.shape[0])
        mlflow.log_param("n_features", X_train.shape[1])

        model = XGBClassifier(eval_metric="logloss", n_jobs=-1, **params)
        model.fit(X_train, y_train)

        mlflow.sklearn.log_model(
            model,
            artifact_path=f"model_{version}",
            registered_model_name=MLFLOW_MODEL_NAME,
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )

    print(f"Modèle XGBoost ({version}) entraîné avec succès.")
    return model


# ==========================================
# ÉVALUATION (avec MLflow)
# ==========================================


def evaluate_model(model, X_test, y_test, version: str | None = None):
    """
    Évalue le modèle, affiche les métriques et les enregistre dans MLflow.
    """
    ver = version or _STATE["version"]
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    print(f"\n===== ÉVALUATION ({ver}) =====")
    print(f"AUC              : {auc:.4f}")
    print(f"Précision (1)    : {precision:.4f}")
    print(f"Rappel (1)       : {recall:.4f}")
    print("\nClassification Report :")
    print(report)
    print("\nMatrice de confusion :")
    print(matrix)

    with _open_run(f"evaluation_{ver}"):
        mlflow.log_metric("auc", auc)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_text(report, f"classification_report_{ver}.txt")
        mlflow.log_text(str(matrix), f"confusion_matrix_{ver}.txt")

    return {"auc": auc, "precision": precision, "recall": recall}


# ==========================================
# SAUVEGARDE / CHARGEMENT
# ==========================================


def save_model(
    model,
    preprocessor,
    model_path: str | None = None,
    preprocessor_path: str | None = None,
    version: str | None = None,
):
    """
    Sauvegarde le modèle et le préprocesseur avec joblib (extension .joblib).
    Les fichiers sont aussi enregistrés comme artefacts MLflow.
    """
    ver = version or _STATE["version"]
    m_path = Path(model_path) if model_path else BASE_DIR / f"model_{ver}.joblib"
    p_path = (
        Path(preprocessor_path)
        if preprocessor_path
        else BASE_DIR / f"preprocessor_{ver}.joblib"
    )

    m_path.parent.mkdir(parents=True, exist_ok=True)
    p_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, m_path)
    joblib.dump(preprocessor, p_path)
    print(f"Modèle sauvegardé -> {m_path}")
    print(f"Préprocesseur sauvegardé -> {p_path}")

    if _STATE["run_id"]:
        with _open_run(f"save_{ver}"):
            mlflow.log_artifact(str(m_path), artifact_path=f"artifacts_{ver}")
            mlflow.log_artifact(str(p_path), artifact_path=f"artifacts_{ver}")


def load_model(
    model_path: str | None = None,
    preprocessor_path: str | None = None,
    version: str = "v1",
):
    """
    Charge un modèle et un préprocesseur sauvegardés (extension .joblib).
    """
    m_path = Path(model_path) if model_path else BASE_DIR / f"model_{version}.joblib"
    p_path = (
        Path(preprocessor_path)
        if preprocessor_path
        else BASE_DIR / f"preprocessor_{version}.joblib"
    )

    model = joblib.load(m_path)
    preprocessor = joblib.load(p_path)
    print(f"Modèle et préprocesseur ({version}) chargés avec succès.")
    return model, preprocessor
