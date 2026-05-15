import json
import numpy as np
import pandas as pd
from pathlib import Path
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from app.schemas import ClientFeatures, PredictionResponse, BatchResponse

# Chemins
BASE          = Path(__file__).resolve().parent.parent / "model"
feature_names = json.loads((BASE / "feature_names.json").read_text())
model_card    = json.loads((BASE / "model_card.json").read_text())

# Chargement via Booster natif
model = xgb.Booster()
model.load_model(str(BASE / "xgboost_churn_v2.ubj"))

app = FastAPI(
    title="Olist Churn Prediction API",
    description="Prédiction du churn client - XGBoost v2",
    version="2.0"
)

def _predict_proba(data: pd.DataFrame) -> np.ndarray:
    dmatrix = xgb.DMatrix(data, feature_names=feature_names)
    return model.predict(dmatrix)

@app.get("/health")
def health():
    return {"status": "ok", "model": model_card["model"]}

@app.get("/model/info")
def model_info():
    return model_card

@app.post("/predict", response_model=PredictionResponse)
def predict(client: ClientFeatures):
    try:
        data  = pd.DataFrame([client.model_dump()],
                              columns=feature_names)
        proba = float(_predict_proba(data)[0])
        churn = int(proba > 0.5)
        niveau = ("eleve" if proba > 0.75
                  else "moyen" if proba > 0.5
                  else "faible")
        return PredictionResponse(
            churn=churn,
            probabilite=round(proba, 4),
            niveau_risque=niveau,
            seuil_decision=0.5
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(clients: list[ClientFeatures]):
    if len(clients) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Maximum 1000 clients par batch")
    try:
        data   = pd.DataFrame(
            [c.model_dump() for c in clients],
            columns=feature_names)
        probas = _predict_proba(data)
        return BatchResponse(
            predictions=[
                {"index": i,
                 "churn": int(p > 0.5),
                 "probabilite": round(float(p), 4)}
                for i, p in enumerate(probas)
            ],
            n_clients=len(clients)
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))