FROM python:3.12-slim

# Dépendances système
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /api

COPY requirements.txt .

# Groupe 1 - packages légers et stables
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    pandas==2.2.3 \
    joblib==1.4.2 \
    scikit-learn==1.4.2

# Groupe 2 - XGBoost seul car volumineux
RUN pip install --no-cache-dir \
    xgboost==2.1.1

# Groupe 3 - API FastAPI
RUN pip install --no-cache-dir \
    fastapi==0.115.0 \
    uvicorn==0.32.0 \
    pydantic==2.13.4 \
    starlette==0.38.6 \
    python-multipart==0.0.28 \
    anyio==4.4.0 \
    httpx==0.27.2

# Groupe 4 - Outils et visualisation
RUN pip install --no-cache-dir \
    pytest==8.3.3 \
    psycopg2-binary==2.9.9 \
    plotly==6.7.0 \
    streamlit==1.35.0

COPY app/        ./app/
COPY model/      ./model/
COPY tests/      ./tests/
COPY conftest.py .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]