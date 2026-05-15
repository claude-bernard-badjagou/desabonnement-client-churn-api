import streamlit as st
import pandas as pd
import numpy as np
import json
import time
import sys
from pathlib import Path
from datetime import datetime
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parent.parent))
from icons import (icon_header, TARGET, PACKAGE, TRUCK, STAR, SLIDERS,
                   CHECK, ALERT, CLOCK, LIST, TRASH, USERS)

st.set_page_config(page_title="Prédiction Churn", page_icon=None, layout="wide")

BASE = Path(__file__).resolve().parent.parent.parent / "model"
LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs"
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
LOGS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

feature_names = json.loads((BASE / "feature_names.json").read_text())


@st.cache_resource
def load_model():
    model = xgb.Booster()
    model.load_model(str(BASE / "xgboost_churn_v2.ubj"))
    return model


model = load_model()


def predict_churn(features_dict):
    df = pd.DataFrame([features_dict], columns=feature_names)
    dmatrix = xgb.DMatrix(df, feature_names=feature_names)
    proba = float(model.predict(dmatrix)[0])
    churn = int(proba > 0.5)
    niveau = "élevé" if proba > 0.75 else "moyen" if proba > 0.5 else "faible"
    return churn, proba, niveau


def log_prediction(features, churn, proba, latency, error=None):
    log_file = LOGS_DIR / "predictions.log"
    entry = {
        "timestamp": datetime.now().isoformat(),
        "features": features,
        "churn": churn,
        "probabilite": proba,
        "latency_ms": latency,
        "error": error
    }
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


def save_prediction_data(features, churn, proba):
    data_file = DATA_DIR / "predictions_history.csv"
    row = {**features, "churn_predicted": churn, "probabilite": proba, "timestamp": datetime.now().isoformat()}
    df_row = pd.DataFrame([row])
    if data_file.exists():
        df_row.to_csv(data_file, mode="a", header=False, index=False)
    else:
        df_row.to_csv(data_file, index=False)


st.markdown(icon_header(TARGET, "Prédiction du Churn Client", level=1), unsafe_allow_html=True)
st.markdown("Ajustez les paramètres du client pour calculer son risque de désabonnement.")

if "df_fidele" not in st.session_state:
    st.session_state.df_fidele = pd.DataFrame()
if "df_instable" not in st.session_state:
    st.session_state.df_instable = pd.DataFrame()

st.sidebar.header("Paramètres Client")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(icon_header(PACKAGE, "Transactions", level=3), unsafe_allow_html=True)
    nb_commandes = st.slider("Nombre de commandes", 1.0, 50.0, 3.0, 1.0)
    total_depense = st.slider("Total dépensé (R$)", 10.0, 5000.0, 250.0, 10.0)
    panier_moyen = st.slider("Panier moyen (R$)", 10.0, 2000.0, 150.0, 5.0)
    panier_max = st.slider("Panier max (R$)", 10.0, 3000.0, 200.0, 10.0)
    panier_std = st.slider("Écart-type panier (R$)", 0.0, 500.0, 0.0, 5.0)
    nb_articles_total = st.slider("Nb articles total", 1.0, 100.0, 2.0, 1.0)
    prix_unitaire_moyen = st.slider("Prix unitaire moyen (R$)", 5.0, 2000.0, 120.0, 5.0)

with col2:
    st.markdown(icon_header(TRUCK, "Livraison et Paiement", level=3), unsafe_allow_html=True)
    frais_livraison_moy = st.slider("Frais livraison moyens (R$)", 0.0, 100.0, 20.0, 1.0)
    nb_modes_paiement = st.slider("Nb modes de paiement", 1.0, 5.0, 1.0, 1.0)
    retard_moyen = st.slider("Retard moyen (jours)", 0.0, 60.0, 0.0, 1.0)
    nb_retards = st.slider("Nombre de retards", 0.0, 20.0, 0.0, 1.0)
    taux_retard = st.slider("Taux de retard", 0.0, 1.0, 0.0, 0.05)

with col3:
    st.markdown(icon_header(STAR, "Avis et Métriques", level=3), unsafe_allow_html=True)
    score_moyen = st.slider("Score moyen avis", 1.0, 5.0, 4.0, 0.1)
    score_min = st.slider("Score minimum avis", 1.0, 5.0, 3.0, 1.0)
    nb_avis = st.slider("Nombre d'avis", 0.0, 30.0, 1.0, 1.0)
    ratio_frais_prix = st.slider("Ratio frais/prix", 0.0, 1.0, 0.2, 0.01)
    log_total_depense = st.number_input("Log(total dépense)", value=round(float(np.log1p(total_depense)), 2))
    log_panier_moyen = st.number_input("Log(panier moyen)", value=round(float(np.log1p(panier_moyen)), 2))
    score_manquant = st.selectbox("Score manquant", [0, 1], index=0)
    customer_state_enc = st.slider("Code état client", 0, 26, 10, 1)

st.markdown("---")

features = {
    "nb_commandes": nb_commandes,
    "total_depense": total_depense,
    "panier_moyen": panier_moyen,
    "panier_max": panier_max,
    "panier_std": panier_std,
    "nb_articles_total": nb_articles_total,
    "prix_unitaire_moyen": prix_unitaire_moyen,
    "frais_livraison_moy": frais_livraison_moy,
    "nb_modes_paiement": nb_modes_paiement,
    "score_moyen": score_moyen,
    "score_min": score_min,
    "nb_avis": nb_avis,
    "retard_moyen": retard_moyen,
    "nb_retards": nb_retards,
    "taux_retard": taux_retard,
    "ratio_frais_prix": ratio_frais_prix,
    "log_total_depense": log_total_depense,
    "log_panier_moyen": log_panier_moyen,
    "score_manquant": score_manquant,
    "customer_state_enc": customer_state_enc,
}

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    predict_btn = st.button("Prédire le Churn", type="primary", use_container_width=True)

if predict_btn:
    start = time.time()
    try:
        churn, proba, niveau = predict_churn(features)
        latency = round((time.time() - start) * 1000, 2)
        log_prediction(features, churn, proba, latency)
        save_prediction_data(features, churn, proba)

        st.markdown("---")
        st.markdown(icon_header(TARGET, "Résultat de la Prédiction", level=3), unsafe_allow_html=True)

        res_col1, res_col2, res_col3 = st.columns(3)
        with res_col1:
            if churn == 1:
                st.error("VA SE DÉSABONNER")
            else:
                st.success("RESTE ABONNÉ")
        with res_col2:
            st.metric("Probabilité de churn", f"{proba:.1%}")
        with res_col3:
            st.metric("Niveau de risque", niveau.capitalize())

        st.info(f"Latence : {latency} ms")

        row_data = {
            "Timestamp": datetime.now().strftime("%H:%M:%S"),
            "Nb Commandes": nb_commandes,
            "Total Dépensé": total_depense,
            "Panier Moyen": panier_moyen,
            "Score Moyen": score_moyen,
            "Retard Moyen": retard_moyen,
            "Probabilité": f"{proba:.4f}",
            "Risque": niveau,
        }

        if churn == 0:
            st.session_state.df_fidele = pd.concat(
                [st.session_state.df_fidele, pd.DataFrame([row_data])],
                ignore_index=True
            )
        else:
            st.session_state.df_instable = pd.concat(
                [st.session_state.df_instable, pd.DataFrame([row_data])],
                ignore_index=True
            )

    except Exception as e:
        latency = round((time.time() - start) * 1000, 2)
        log_prediction(features, None, None, latency, error=str(e))
        st.error(f"Erreur lors de la prédiction : {e}")

st.markdown("---")
st.markdown(icon_header(LIST, "Clients Classifiés", level=2), unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Fidèles (Reste abonné)", "Instables (Va se désabonner)"])

with tab1:
    if st.session_state.df_fidele.empty:
        st.info("Aucun client fidèle détecté pour l'instant.")
    else:
        st.dataframe(st.session_state.df_fidele, use_container_width=True)
        st.metric("Total clients fidèles", len(st.session_state.df_fidele))

with tab2:
    if st.session_state.df_instable.empty:
        st.info("Aucun client instable détecté pour l'instant.")
    else:
        st.dataframe(st.session_state.df_instable, use_container_width=True)
        st.metric("Total clients instables", len(st.session_state.df_instable))

col_clear1, col_clear2 = st.columns(2)
with col_clear1:
    if st.button("Réinitialiser Fidèles"):
        st.session_state.df_fidele = pd.DataFrame()
        st.rerun()
with col_clear2:
    if st.button("Réinitialiser Instables"):
        st.session_state.df_instable = pd.DataFrame()
        st.rerun()
