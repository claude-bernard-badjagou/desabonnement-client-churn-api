from pydantic import BaseModel, Field

class ClientFeatures(BaseModel):
    nb_commandes:        float = Field(..., json_schema_extra={"example": 1.0})
    total_depense:       float = Field(..., json_schema_extra={"example": 150.0})
    panier_moyen:        float = Field(..., json_schema_extra={"example": 150.0})
    panier_max:          float = Field(..., json_schema_extra={"example": 150.0})
    panier_std:          float = Field(0.0,  json_schema_extra={"example": 0.0})
    nb_articles_total:   float = Field(..., json_schema_extra={"example": 1.0})
    prix_unitaire_moyen: float = Field(..., json_schema_extra={"example": 120.0})
    frais_livraison_moy: float = Field(..., json_schema_extra={"example": 30.0})
    nb_modes_paiement:   float = Field(..., json_schema_extra={"example": 1.0})
    score_moyen:         float = Field(..., json_schema_extra={"example": 4.0})
    score_min:           float = Field(..., json_schema_extra={"example": 4.0})
    nb_avis:             float = Field(..., json_schema_extra={"example": 1.0})
    retard_moyen:        float = Field(0.0,  json_schema_extra={"example": 0.0})
    nb_retards:          float = Field(0.0,  json_schema_extra={"example": 0.0})
    taux_retard:         float = Field(0.0,  json_schema_extra={"example": 0.0})
    ratio_frais_prix:    float = Field(..., json_schema_extra={"example": 0.25})
    log_total_depense:   float = Field(..., json_schema_extra={"example": 5.01})
    log_panier_moyen:    float = Field(..., json_schema_extra={"example": 5.01})
    score_manquant:      int   = Field(0,    json_schema_extra={"example": 0})
    customer_state_enc:  int   = Field(..., json_schema_extra={"example": 10})

class PredictionResponse(BaseModel):
    churn:          int
    probabilite:    float
    niveau_risque:  str
    seuil_decision: float

class BatchResponse(BaseModel):
    predictions: list
    n_clients:   int