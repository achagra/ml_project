"""
Atelier 4 : Exposition de la fonction predict() via FastAPI
Projet : prédiction de la réadmission de patients diabétiques.

Lancer :  uvicorn app:app --reload --host 0.0.0.0 --port 8000
Docs   :  http://127.0.0.1:8000/docs
"""
import os
from typing import Any, Dict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
PREPROCESSOR_PATH = os.getenv("PREPROCESSOR_PATH", "preprocessor.joblib")

# --- Chargement du modèle et du préprocesseur depuis le disque ---------------
try:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    EXPECTED_COLUMNS = list(preprocessor.feature_names_in_)
    print(f"Model loaded from {MODEL_PATH}")
    print(f"Preprocessor loaded from {PREPROCESSOR_PATH}")
except Exception as exc:
    model, preprocessor, EXPECTED_COLUMNS = None, None, []
    print(f"Erreur de chargement ({MODEL_PATH} / {PREPROCESSOR_PATH}) : {exc}")

app = FastAPI(title="Readmission Prediction API", version="0.1.0")

# Message affiché selon la valeur prédite (modifiable)
MESSAGES = {
    1: "Changement de médicament",
    0: "Pas de changement de médicament",
}


class PredictRequest(BaseModel):
    features: Dict[str, Any]


@app.get("/")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "expected_features": EXPECTED_COLUMNS,
    }


@app.post("/predict")
def predict(request: PredictRequest):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.

    Args:
        features (dict): dictionnaire contenant les caractéristiques du patient.
    Returns:
        dict: {"prediction": 0 ou 1, "probability": float}
              1 = patient réadmis (<30 ou >30 jours), 0 = non réadmis.
    Raises:
        HTTPException: si une erreur survient pendant la prédiction.
    """
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle ou préprocesseur non chargé. Vérifiez MODEL_PATH et PREPROCESSOR_PATH.",
        )

    unknown = set(request.features) - set(EXPECTED_COLUMNS)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Caractéristiques inconnues : {sorted(unknown)}",
        )

    try:
        # Une ligne, colonnes dans l'ordre attendu (les absentes deviennent NaN)
        df = pd.DataFrame([request.features]).reindex(columns=EXPECTED_COLUMNS)
        X = preprocessor.transform(df)
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])
        return {
            "prediction": prediction,
            "message": MESSAGES[prediction],
            "probability": round(probability, 4),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {exc}")
