# Olist - API de Prédiction de Désabonnement Client

API de prédiction du churn client construite avec FastAPI et XGBoost, accompagnée d'un tableau de bord Streamlit pour la visualisation, le monitoring et la détection de dérive. Données utilisées : Brazilian E-Commerce Public Dataset by Olist (https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

## Architecture

```
.
├── app/
│   ├── main.py              # Application FastAPI (endpoints API)
│   └── schemas.py           # Modèles Pydantic (validation requêtes/réponses)
├── model/
│   ├── xgboost_churn_v2.ubj # Modèle XGBoost entraîné
│   ├── feature_names.json   # Noms des 20 features
│   └── model_card.json      # Métadonnées et métriques du modèle
├── streamlit_app/
│   ├── app.py               # Page d'accueil Streamlit
│   ├── icons.py             # Icônes SVG inline
│   └── pages/
│       ├── 1_Prediction.py      # Prédiction interactive + classification
│       ├── 2_Monitoring.py      # Monitoring latence, erreurs, métriques
│       └── 3_Drift_Detection.py # Détection de dérive + réentraînement
├── tests/
│   └── test_api.py          # Tests d'intégration FastAPI
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Modèle

| Métrique | Valeur |
|----------|--------|
| Algorithme | XGBoost v2 |
| AUC-ROC | 0.865 |
| F1-Score | 0.7958 |
| Features | 20 |
| Données d'entraînement | 67 267 clients |
| Seuil de décision | 0.5 |

### Features utilisées

- **Transactions** : nb_commandes, total_depense, panier_moyen, panier_max, panier_std, nb_articles_total, prix_unitaire_moyen
- **Livraison** : frais_livraison_moy, retard_moyen, nb_retards, taux_retard
- **Paiement** : nb_modes_paiement
- **Avis** : score_moyen, score_min, nb_avis
- **Engineered** : log_total_depense, log_panier_moyen, ratio_frais_prix, score_manquant
- **Catégorielle** : customer_state_enc (état encodé en entier)

### Niveaux de risque

| Probabilité | Niveau | Classification |
|-------------|--------|----------------|
| < 0.5 | Faible | Reste abonné |
| 0.5 - 0.75 | Moyen | Va se désabonner |
| > 0.75 | Élevé | Va se désabonner |

## Installation

```bash
# Cloner le dépôt
git clone <url-du-repo>
cd api-desabonnement-client

# Créer l'environnement virtuel
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# ou .venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt
```

## Utilisation

### API FastAPI

```bash
# Serveur de développement
uvicorn app.main:app --reload

# Production
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Endpoints :**

| Méthode | Route | Description |
|---------|-------|-------------|
| GET | `/health` | Vérification de l'état du service |
| GET | `/model/info` | Métadonnées du modèle |
| POST | `/predict` | Prédiction pour un client |
| POST | `/predict/batch` | Prédiction par lot (max 1000) |

### Application Streamlit

```bash
streamlit run streamlit_app/app.py
```

**Pages :**

1. **Prédiction** : Curseurs interactifs pour les 20 features, prédiction en temps réel, classification dynamique dans deux DataFrames (Fidèles / Instables)
2. **Monitoring** : Lecture des logs de prédiction, latence moyenne et P95, taux d'erreur, taux de churn, graphiques Plotly
3. **Détection de Dérive** : Calcul du PSI et test de Kolmogorov-Smirnov par feature, visualisation des distributions, bouton de réentraînement du modèle

## Tests

```bash
pytest tests/ -v
```

## Déploiement Streamlit Cloud

1. Pousser le dépôt sur GitHub
2. Connecter le repo sur [share.streamlit.io](https://share.streamlit.io)
3. Configurer :
   - **Main file path** : `streamlit_app/app.py`
   - **Python version** : 3.12

## Docker

```bash
docker-compose up --build
```

## Décisions techniques

- Le modèle est chargé une seule fois au démarrage via `xgb.Booster` (format natif `.ubj`)
- Le batch est limité à 1000 clients pour éviter l'épuisement mémoire
- `customer_state_enc` est un entier pré-encodé (mapping états brésiliens)
- Les features temporelles (recence_jours, anciennete_jours, mois_premiere, trimestre_premier) sont exclues du modèle
- La détection de dérive utilise le PSI (seuil 0.2) et le test KS (seuil p < 0.05)
- Le réentraînement sauvegarde un modèle séparé (`xgboost_churn_v2_retrained.ubj`) sans écraser l'original.
