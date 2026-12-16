"""
API para el modelo Remote Work Productivity:
- XGBClassifier: predice burnout_level (Low, Medium, High).
- XGBRegressor: predice productivity_score.

Antes de iniciar:
1. Vuelve a ejecutar la celda de preprocesamiento (OneHotEncoder) del notebook.
2. Actualiza el paquete serializado según el bloque indicado después de este archivo.
3. Guarda modelo_burnout_and_productivity (1).joblib en la misma carpeta que app.py.
"""

import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "modelo_burnout_and_productivity.joblib")
    )
)

BURNOUT_LABELS = {0: "Low", 1: "Medium", 2: "High"}

# Estas columnas corresponden a las características numéricas usadas
# por el notebook (sin employee_id ni las variables objetivo).
NUMERIC_FEATURES = [
    "age",
    "year",
    "weekly_hours_worked",
    "tasks_completed",
    "sleep_hours_avg",
    "exercise_frequency_per_week",
    "mental_health_score",
    "job_satisfaction",
    "salary_usd",
]

CATEGORICAL_FEATURES = ["industry", "country", "work_mode"]

app = FastAPI(
    title="Remote Work Productivity API",
    description=(
        "API para predecir el nivel de burnout y el puntaje de productividad "
        "de trabajadores remotos e híbridos."
    ),
    version="1.0.0",
)

# CORS:
# En producción, define CORS_ORIGINS con los dominios permitidos separados por coma.
# Ejemplo: CORS_ORIGINS=https://mi-frontend.com,https://app.miempresa.com
_origins_env = os.getenv("CORS_ORIGINS", "*")
_allowed_origins = (
    ["*"] if _origins_env.strip() == "*" else
    [origin.strip() for origin in _origins_env.split(",") if origin.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False if "*" in _allowed_origins else True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    age: float = Field(..., description="Edad del trabajador")
    year: int = Field(..., description="Año de referencia")
    weekly_hours_worked: float = Field(..., description="Horas trabajadas por semana")
    tasks_completed: float = Field(..., description="Tareas completadas")
    sleep_hours_avg: float = Field(..., description="Promedio de horas de sueño")
    exercise_frequency_per_week: float = Field(
        ..., description="Frecuencia de ejercicio por semana"
    )
    mental_health_score: float = Field(..., description="Puntaje de salud mental")
    job_satisfaction: float = Field(..., description="Nivel de satisfacción laboral")
    salary_usd: float = Field(..., description="Salario anual en USD")

    industry: str = Field(..., min_length=1)
    country: str = Field(..., min_length=1)
    work_mode: Literal["Remote", "Hybrid", "On-site"]


# El paquete se carga al iniciar la aplicación.
try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo en {MODEL_PATH}. "
            "Ejecuta la celda de serialización del notebook y copia el .joblib aquí."
        )

    model_package = joblib.load(MODEL_PATH)
    classifier = model_package["modelo_clasificador"]
    regressor = model_package["modelo_regresor"]

    # El notebook original no guardaba el OneHotEncoder.
    # La API lo necesita para transformar las categorías igual que durante el entrenamiento.
    encoder = model_package.get("encoder_ohe")
    if encoder is None:
        raise RuntimeError(
            "El paquete .joblib no contiene 'encoder_ohe'. "
            "Actualiza la celda 42 del notebook siguiendo las instrucciones "
            "incluidas en la respuesta y vuelve a generar el archivo .joblib."
        )

    model_features = model_package["variables_clasificacion"]
    if model_features != model_package["variables_regresion"]:
        raise RuntimeError(
            "Los modelos no tienen la misma lista/orden de características."
        )

except Exception as exc:
    # Se conserva el detalle para que el error de configuración sea claro al arrancar.
    raise RuntimeError(f"No fue posible cargar los modelos: {exc}") from exc


@app.get("/")
def root():
    return {
        "message": "Remote Work Productivity API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_file": MODEL_PATH.name,
    }


@app.get("/metadata")
def metadata():
    return {
        "classification_target": "burnout_level",
        "regression_target": "productivity_score",
        "burnout_classes": list(BURNOUT_LABELS.values()),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "model_features_count": len(model_features),
        "metrics": model_package.get("metricas", {}),
    }


@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        values = payload.model_dump()

        numeric_df = pd.DataFrame(
            [{column: values[column] for column in NUMERIC_FEATURES}]
        )
        categorical_df = pd.DataFrame(
            [{column: values[column] for column in CATEGORICAL_FEATURES}]
        )

        encoded_array = encoder.transform(categorical_df)
        encoded_columns = encoder.get_feature_names_out(CATEGORICAL_FEATURES)
        encoded_df = pd.DataFrame(encoded_array, columns=encoded_columns)

        # Construir exactamente las columnas y el orden usados en el entrenamiento.
        model_input = pd.concat(
            [numeric_df.reset_index(drop=True), encoded_df.reset_index(drop=True)],
            axis=1,
        )
        model_input = model_input.reindex(columns=model_features, fill_value=0)

        if model_input.isnull().any().any():
            raise ValueError("La entrada produjo valores nulos después del preprocesamiento.")

        burnout_code = int(classifier.predict(model_input)[0])
        productivity_score = float(regressor.predict(model_input)[0])

        result = {
            "burnout_level": BURNOUT_LABELS.get(burnout_code, str(burnout_code)),
            "burnout_code": burnout_code,
            "productivity_score": round(productivity_score, 2),
        }

        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(model_input)[0]
            result["burnout_probabilities"] = {
                BURNOUT_LABELS.get(int(class_id), str(class_id)): round(float(prob), 4)
                for class_id, prob in zip(classifier.classes_, probabilities)
            }

        return result

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Error al generar la predicción: {str(exc)}",
        ) from exc
