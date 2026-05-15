from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

CLIENT_RISQUE = {
    "nb_commandes": 1, "total_depense": 250.0,
    "panier_moyen": 250.0, "panier_max": 250.0,
    "panier_std": 0.0, "nb_articles_total": 1,
    "prix_unitaire_moyen": 200.0, "frais_livraison_moy": 50.0,
    "nb_modes_paiement": 1, "score_moyen": 2.0,
    "score_min": 2.0, "nb_avis": 1, "retard_moyen": 5.0,
    "nb_retards": 1, "taux_retard": 1.0,
    "ratio_frais_prix": 0.25, "log_total_depense": 5.52,
    "log_panier_moyen": 5.52, "score_manquant": 0,
    "customer_state_enc": 10
}

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    assert "auc_roc" in r.json()

def test_predict():
    r = client.post("/predict", json=CLIENT_RISQUE)
    assert r.status_code == 200
    data = r.json()
    assert "churn" in data
    assert 0.0 <= data["probabilite"] <= 1.0

def test_predict_batch():
    r = client.post("/predict/batch",
                    json=[CLIENT_RISQUE, CLIENT_RISQUE])
    assert r.status_code == 200
    assert r.json()["n_clients"] == 2