import streamlit as st
import pandas as pd
import json
import sys
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from icons import (icon_header, CHART, ACTIVITY, CLOCK, ALERT, PIE_CHART,
                   BAR_CHART, LIST, TRENDING_UP, REFRESH, SLIDERS)

st.set_page_config(page_title="Monitoring", page_icon=None, layout="wide")

LOGS_DIR = Path(__file__).resolve().parent.parent.parent / "logs"


def load_logs():
    log_file = LOGS_DIR / "predictions.log"
    if not log_file.exists():
        return pd.DataFrame()
    entries = []
    with open(log_file, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if not entries:
        return pd.DataFrame()
    df = pd.DataFrame(entries)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


st.markdown(icon_header(CHART, "Monitoring des Prédictions", level=1), unsafe_allow_html=True)
st.markdown("Suivi en temps réel de la performance et de l'utilisation de l'API de prédiction.")

if st.button("Rafraîchir les données"):
    st.rerun()

df = load_logs()

if df.empty:
    st.warning("Aucun log de prédiction disponible. Effectuez des prédictions sur la page Prédiction pour générer des données.")
    st.stop()

total_predictions = len(df)
errors = df["error"].notna().sum()
taux_erreur = errors / total_predictions * 100 if total_predictions > 0 else 0
latence_moyenne = df["latency_ms"].mean()
latence_p95 = df["latency_ms"].quantile(0.95)
churn_count = df[df["error"].isna()]["churn"].sum()
non_churn_count = total_predictions - errors - churn_count
taux_churn = churn_count / (total_predictions - errors) * 100 if (total_predictions - errors) > 0 else 0

st.markdown("---")
st.markdown(icon_header(ACTIVITY, "Métriques Globales", level=2), unsafe_allow_html=True)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Prédictions", total_predictions)
with col2:
    st.metric("Taux d'Erreur", f"{taux_erreur:.1f}%", delta=f"{errors} erreurs")
with col3:
    st.metric("Latence Moyenne", f"{latence_moyenne:.1f} ms")
with col4:
    st.metric("Latence P95", f"{latence_p95:.1f} ms")
with col5:
    st.metric("Taux de Churn", f"{taux_churn:.1f}%")

st.markdown("---")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown(icon_header(CLOCK, "Latence au fil du temps", level=3), unsafe_allow_html=True)
    df_valid = df[df["error"].isna()].copy()
    if not df_valid.empty:
        fig_latency = px.line(
            df_valid,
            x="timestamp",
            y="latency_ms",
            title="Latence des prédictions (ms)",
            labels={"latency_ms": "Latence (ms)", "timestamp": "Temps"}
        )
        fig_latency.add_hline(y=latence_moyenne, line_dash="dash", line_color="orange",
                              annotation_text=f"Moyenne : {latence_moyenne:.1f} ms")
        st.plotly_chart(fig_latency, use_container_width=True)
    else:
        st.info("Pas de données de latence valides.")

with col_right:
    st.markdown(icon_header(PIE_CHART, "Distribution Churn vs Non-Churn", level=3), unsafe_allow_html=True)
    fig_pie = go.Figure(data=[go.Pie(
        labels=["Fidèle", "Churn"],
        values=[non_churn_count, churn_count],
        marker_colors=["#2ecc71", "#e74c3c"],
        hole=0.4
    )])
    fig_pie.update_layout(title="Répartition des prédictions")
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")
st.markdown(icon_header(TRENDING_UP, "Évolution du taux de churn", level=2), unsafe_allow_html=True)

df_valid = df[df["error"].isna()].copy()
if not df_valid.empty and len(df_valid) >= 2:
    df_valid = df_valid.sort_values("timestamp")
    df_valid["churn_cumul"] = df_valid["churn"].expanding().mean() * 100
    fig_churn_rate = px.area(
        df_valid,
        x="timestamp",
        y="churn_cumul",
        title="Taux de churn cumulé (%)",
        labels={"churn_cumul": "Taux de churn (%)", "timestamp": "Temps"}
    )
    fig_churn_rate.update_traces(fill="tozeroy", line_color="#e74c3c")
    st.plotly_chart(fig_churn_rate, use_container_width=True)

st.markdown("---")
st.markdown(icon_header(BAR_CHART, "Distribution des probabilités", level=2), unsafe_allow_html=True)

if not df_valid.empty:
    fig_hist = px.histogram(
        df_valid,
        x="probabilite",
        nbins=20,
        title="Distribution des probabilités de churn",
        labels={"probabilite": "Probabilité de churn"},
        color_discrete_sequence=["#3498db"]
    )
    fig_hist.add_vline(x=0.5, line_dash="dash", line_color="red",
                       annotation_text="Seuil (0.5)")
    st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")
st.markdown(icon_header(LIST, "Dernières Prédictions", level=2), unsafe_allow_html=True)

df_display = df.sort_values("timestamp", ascending=False).head(20).copy()
df_display["timestamp"] = df_display["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
cols_display = ["timestamp", "churn", "probabilite", "latency_ms", "error"]
available_cols = [c for c in cols_display if c in df_display.columns]
st.dataframe(df_display[available_cols], use_container_width=True)

st.markdown("---")
st.markdown(icon_header(SLIDERS, "Résumé Statistique", level=2), unsafe_allow_html=True)

col_s1, col_s2 = st.columns(2)
with col_s1:
    st.markdown("**Latence (ms)**")
    latency_stats = df["latency_ms"].describe()
    st.dataframe(latency_stats.to_frame("Valeur"), use_container_width=True)

with col_s2:
    st.markdown("**Probabilité de churn**")
    if "probabilite" in df.columns:
        stats_p = df_valid["probabilite"].describe()
        st.dataframe(stats_p.to_frame("Valeur"), use_container_width=True)
