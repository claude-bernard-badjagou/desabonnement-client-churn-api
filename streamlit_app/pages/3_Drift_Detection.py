import streamlit as st
import pandas as pd
import numpy as np
import json
import sys
import xgboost as xgb
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).parent.parent))
from icons import (icon_header, REFRESH, LAYERS, BAR_CHART, ALERT,
                   CHECK, ZAP, DATABASE, PLAY, LIST, TRENDING_DOWN)

st.set_page_config(page_title="Détection de Dérive", page_icon=None, layout="wide")

BASE = Path(__file__).resolve().parent.parent.parent / "model"
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs"

feature_names = json.loads((BASE / "feature_names.json").read_text())
model_card = json.loads((BASE / "model_card.json").read_text())

REFERENCE_STATS = {
    "nb_commandes": {"mean": 1.8, "std": 2.5},
    "total_depense": {"mean": 250.0, "std": 350.0},
    "panier_moyen": {"mean": 160.0, "std": 120.0},
    "panier_max": {"mean": 200.0, "std": 180.0},
    "score_moyen": {"mean": 4.0, "std": 1.0},
    "retard_moyen": {"mean": 5.0, "std": 10.0},
    "nb_retards": {"mean": 0.3, "std": 0.8},
    "taux_retard": {"mean": 0.15, "std": 0.3},
    "frais_livraison_moy": {"mean": 20.0, "std": 12.0},
    "ratio_frais_prix": {"mean": 0.18, "std": 0.12},
}


@st.cache_resource
def load_model():
    model = xgb.Booster()
    model.load_model(str(BASE / "xgboost_churn_v2.ubj"))
    return model


def load_prediction_history():
    data_file = DATA_DIR / "predictions_history.csv"
    if not data_file.exists():
        return pd.DataFrame()
    df = pd.read_csv(data_file)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def compute_psi(reference, current, bins=10):
    min_val = min(reference.min(), current.min())
    max_val = max(reference.max(), current.max())
    breakpoints = np.linspace(min_val, max_val, bins + 1)

    ref_counts = np.histogram(reference, bins=breakpoints)[0]
    cur_counts = np.histogram(current, bins=breakpoints)[0]

    ref_pct = (ref_counts + 1) / (ref_counts.sum() + bins)
    cur_pct = (cur_counts + 1) / (cur_counts.sum() + bins)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return psi


def detect_drift(df):
    drift_results = {}
    for feature, ref_stat in REFERENCE_STATS.items():
        if feature not in df.columns:
            continue
        current_values = df[feature].dropna()
        if len(current_values) < 5:
            continue

        current_mean = current_values.mean()
        ref_mean = ref_stat["mean"]
        ref_std = ref_stat["std"]

        ref_dist = np.random.normal(ref_mean, ref_std, max(len(current_values), 100))
        ks_stat, ks_pvalue = sp_stats.ks_2samp(ref_dist, current_values)

        psi = compute_psi(ref_dist, current_values.values)

        drift_detected = psi > 0.2 or ks_pvalue < 0.05

        drift_results[feature] = {
            "ref_mean": ref_mean,
            "current_mean": round(current_mean, 3),
            "ks_stat": round(ks_stat, 4),
            "ks_pvalue": round(ks_pvalue, 4),
            "psi": round(psi, 4),
            "drift": drift_detected
        }
    return drift_results


def retrain_model(df):
    np.random.seed(42)
    synthetic_labels = (df["probabilite"] > 0.5).astype(int) if "probabilite" in df.columns else np.random.randint(0, 2, len(df))

    feature_cols = [c for c in feature_names if c in df.columns]
    X = df[feature_cols].copy()

    for col in feature_names:
        if col not in X.columns:
            X[col] = 0.0

    X = X[feature_names]
    y = synthetic_labels[:len(X)]

    dtrain = xgb.DMatrix(X, label=y, feature_names=feature_names)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42
    }

    model_new = xgb.train(params, dtrain, num_boost_round=100)

    new_model_path = BASE / "xgboost_churn_v2_retrained.ubj"
    model_new.save_model(str(new_model_path))

    updated_card = model_card.copy()
    updated_card["version"] = "2.1-retrained"
    updated_card["retrained_at"] = datetime.now().isoformat()
    updated_card["n_train_new"] = len(X)
    with open(BASE / "model_card_retrained.json", "w") as f:
        json.dump(updated_card, f, indent=2)

    return new_model_path, len(X)


st.markdown(icon_header(REFRESH, "Détection de Dérive du Modèle", level=1), unsafe_allow_html=True)
st.markdown("Analyse la dérive des données (data drift) et propose un réentraînement si nécessaire.")

if st.button("Rafraîchir l'analyse"):
    st.rerun()

df = load_prediction_history()

if df.empty:
    st.warning("Aucune donnée de prédiction historique disponible. Effectuez des prédictions pour alimenter l'analyse de dérive.")
    st.stop()

st.markdown("---")
st.markdown(icon_header(DATABASE, "Statistiques des données récentes", level=2), unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Nombre d'observations", len(df))
with col2:
    if "timestamp" in df.columns:
        span = (df["timestamp"].max() - df["timestamp"].min())
        st.metric("Période couverte", f"{span.days} jours" if span.days > 0 else f"{span.seconds // 3600} heures")
with col3:
    if "churn_predicted" in df.columns:
        taux = df["churn_predicted"].mean() * 100
        st.metric("Taux de churn observé", f"{taux:.1f}%")

st.markdown("---")
st.markdown(icon_header(LAYERS, "Analyse de Dérive par Feature", level=2), unsafe_allow_html=True)

drift_results = detect_drift(df)

if not drift_results:
    st.info("Pas assez de données pour détecter la dérive (minimum 5 observations requises).")
    st.stop()

drift_df = pd.DataFrame(drift_results).T
drift_df.index.name = "Feature"
drift_df = drift_df.reset_index()

n_drifted = drift_df["drift"].sum()
n_total = len(drift_df)

col_d1, col_d2, col_d3 = st.columns(3)
with col_d1:
    st.metric("Features analysées", n_total)
with col_d2:
    if n_drifted > 0:
        st.metric("Features en dérive", n_drifted, delta="Attention", delta_color="inverse")
    else:
        st.metric("Features en dérive", 0, delta="Stable")
with col_d3:
    drift_score = n_drifted / n_total * 100 if n_total > 0 else 0
    st.metric("Score de dérive global", f"{drift_score:.0f}%")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["Tableau de dérive", "Visualisation PSI", "Comparaison distributions"])

with tab1:
    styled_df = drift_df.copy()
    styled_df["Statut"] = styled_df["drift"].map({True: "DÉRIVE", False: "Stable"})
    display_cols = ["Feature", "ref_mean", "current_mean", "psi", "ks_pvalue", "Statut"]
    available = [c for c in display_cols if c in styled_df.columns]
    st.dataframe(
        styled_df[available].rename(columns={
            "ref_mean": "Moyenne Réf.",
            "current_mean": "Moyenne Actuelle",
            "psi": "PSI",
            "ks_pvalue": "KS p-value"
        }),
        use_container_width=True
    )

with tab2:
    fig_psi = px.bar(
        drift_df,
        x="Feature",
        y="psi",
        color="drift",
        color_discrete_map={True: "#e74c3c", False: "#2ecc71"},
        title="Population Stability Index (PSI) par Feature",
        labels={"psi": "PSI", "drift": "Dérive détectée"}
    )
    fig_psi.add_hline(y=0.1, line_dash="dash", line_color="orange",
                      annotation_text="Seuil attention (0.1)")
    fig_psi.add_hline(y=0.2, line_dash="dash", line_color="red",
                      annotation_text="Seuil dérive (0.2)")
    st.plotly_chart(fig_psi, use_container_width=True)

with tab3:
    feature_select = st.selectbox(
        "Sélectionner une feature à comparer",
        [f for f in REFERENCE_STATS.keys() if f in df.columns]
    )
    if feature_select:
        ref_data = np.random.normal(
            REFERENCE_STATS[feature_select]["mean"],
            REFERENCE_STATS[feature_select]["std"],
            max(len(df), 100)
        )
        current_data = df[feature_select].dropna().values

        fig_comp = go.Figure()
        fig_comp.add_trace(go.Histogram(
            x=ref_data, name="Référence (entraînement)",
            opacity=0.6, marker_color="#3498db", nbinsx=30
        ))
        fig_comp.add_trace(go.Histogram(
            x=current_data, name="Données actuelles",
            opacity=0.6, marker_color="#e74c3c", nbinsx=30
        ))
        fig_comp.update_layout(
            barmode="overlay",
            title=f"Distribution : {feature_select}",
            xaxis_title=feature_select,
            yaxis_title="Fréquence"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

st.markdown("---")
st.markdown(icon_header(ZAP, "Réentraînement du Modèle", level=2), unsafe_allow_html=True)

if n_drifted > 0:
    st.warning(f"""
    **Dérive détectée sur {n_drifted}/{n_total} features.**

    Features concernées : {', '.join(drift_df[drift_df['drift']]['Feature'].tolist())}

    **Recommandation** : Un réentraînement du modèle est conseillé pour maintenir la performance prédictive.
    """)
elif len(df) > 50:
    st.info("Aucune dérive significative détectée. Le modèle reste stable.")
else:
    st.info("Pas assez de données pour une conclusion fiable sur la dérive.")

st.markdown("---")

col_retrain1, col_retrain2 = st.columns([1, 3])

with col_retrain1:
    retrain_btn = st.button(
        "Lancer le Réentraînement",
        type="primary",
        use_container_width=True,
        help="Réentraîne le modèle XGBoost avec les nouvelles données collectées"
    )

with col_retrain2:
    st.markdown("""
    Le réentraînement va :
    1. Charger les données de prédiction historiques
    2. Entraîner un nouveau modèle XGBoost avec les paramètres optimisés
    3. Sauvegarder le modèle réentraîné (xgboost_churn_v2_retrained.ubj)
    """)

if retrain_btn:
    if len(df) < 10:
        st.error("Pas assez de données pour réentraîner (minimum 10 observations requises).")
    else:
        with st.spinner("Réentraînement en cours..."):
            try:
                model_path, n_samples = retrain_model(df)
                st.success(f"""
                **Réentraînement terminé avec succès.**

                - Modèle sauvegardé : `{model_path.name}`
                - Données utilisées : {n_samples} observations
                - Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

                Le nouveau modèle est disponible sous `model/xgboost_churn_v2_retrained.ubj`.
                Pour l'utiliser en production, remplacez le modèle actuel.
                """)

                retrain_log = {
                    "timestamp": datetime.now().isoformat(),
                    "n_samples": n_samples,
                    "n_features_drifted": int(n_drifted),
                    "model_path": str(model_path)
                }
                log_file = LOGS_DIR / "retrain.log"
                with open(log_file, "a") as f:
                    f.write(json.dumps(retrain_log) + "\n")

            except Exception as e:
                st.error(f"Erreur lors du réentraînement : {e}")

st.markdown("---")
st.markdown(icon_header(LIST, "Historique des Réentraînements", level=2), unsafe_allow_html=True)

retrain_log_file = LOGS_DIR / "retrain.log"
if retrain_log_file.exists():
    entries = []
    with open(retrain_log_file, "r") as f:
        for line in f:
            if line.strip():
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if entries:
        df_retrain = pd.DataFrame(entries)
        df_retrain["timestamp"] = pd.to_datetime(df_retrain["timestamp"])
        st.dataframe(df_retrain, use_container_width=True)
    else:
        st.info("Aucun réentraînement effectué.")
else:
    st.info("Aucun réentraînement effectué.")
