import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from icons import icon_header, HOME, TARGET, CHART, REFRESH

st.set_page_config(
    page_title="Olist - Churn Prediction",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.sidebar.title("Navigation")
st.sidebar.markdown("---")
st.sidebar.info("Olist Churn Prediction\nXGBoost v2 | AUC-ROC: 0.865")

st.markdown(icon_header(HOME, "Olist - Prediction de Désabonnement Client", level=1), unsafe_allow_html=True)

st.markdown("""
### Bienvenue sur le tableau de bord de prédiction du churn client

Cette application vous donne :

- **Prédiction** : Calculer le risque de churn pour un client et classer les résultats
- **Monitoring** : Suivre la latence, le taux d'erreurs et les métriques de prédiction
- **Détection de Dérive** : Détecter la dérive du modèle et déclencher un réentrainement



#### Modèle actuel
| Métrique | Valeur |
|----------|--------|
| Modèle | XGBoost v2 |
| AUC-ROC | 0.865 |
| F1-Score | 0.7958 |
| Features | 20 |
| Seuil de churn | 0.5 |

            
Utilisez la barre latérale pour naviguer entre les pages.
""")
