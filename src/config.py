"""Configuración global del proyecto (rutas, semillas e hiperparámetros)."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Las bases de datos SQLite pueden estar en la raíz del proyecto o en data/
def _buscar_db(nombre: str) -> Path:
    for carpeta in (RAIZ, RAIZ / "data"):
        if (carpeta / nombre).exists():
            return carpeta / nombre
    return RAIZ / "data" / nombre

DB_FRAUDE = _buscar_db("fintech_fraud.db")
DB_RED = _buscar_db("smart_grid_energy.db")
DB_CHURN = _buscar_db("ecommerce_churn_ltv.db")

DIR_LIMPIOS = RAIZ / "data_limpia"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"
DIR_TABLAS = DIR_RESULTADOS / "tablas"
DIR_METRICAS = DIR_RESULTADOS / "metricas"
DIR_INFORME = RAIZ / "informe"

for _d in (DIR_LIMPIOS, DIR_FIGURAS, DIR_TABLAS, DIR_METRICAS, DIR_INFORME):
    _d.mkdir(parents=True, exist_ok=True)

SEMILLA = 42

# Valores centinela detectados en las bases (errores de captura de los sensores/sistemas)
CENTINELAS = [-999.0, 999999.9]

# Tamaño de las muestras estratificadas usadas para modelar (las tablas completas se limpian
# en la fase ETL, pero entrenar 3 modelos x 3 casos sobre millones de filas no es práctico).
MUESTRA_FRAUDE = 600_000
MUESTRA_CHURN = 400_000
MUESTRA_RED = 600_000

# ------------------------- Criterios de convergencia -------------------------
# Regresión logística: entre 150 y 300 iteraciones máximas
LR_MAX_ITER = 300
LR_PUNTOS_CURVA = [5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 300]

# XGBoost: techo de 800 a 1,000 árboles con learning_rate = 0.05
XGB_N_ESTIMATORS = 1000
XGB_LEARNING_RATE = 0.05
XGB_MAX_DEPTH = 6
XGB_EARLY_STOPPING = 50

# Red neuronal (backpropagation): mínimo 50 épocas y se continúa hasta encontrar el óptimo
MLP_CAPAS = (128, 64, 32)
MLP_MIN_EPOCAS = 50
MLP_MAX_EPOCAS = 150
MLP_PACIENCIA = 15
MLP_BATCH = 1024
MLP_LR = 1e-3
MLP_ALPHA = 1e-5

# ------------------------- Datos de la portada del informe -------------------------
# Edita estos valores y ejecuta `python main.py informe` para regenerar el PDF.
INSTITUCION = "[Nombre de la Universidad]"
DIVISION = "[División / Dirección Académica]"
CARRERA = "[Nombre de la carrera]"
ASIGNATURA = "Extracción de Conocimiento en Bases de Datos"
TITULO_INFORME = "Proyecto Parcial 2: Detección de Fraude, Abandono de Clientes y Estabilidad de Red Eléctrica"
ALUMNOS = ["[Nombre completo del alumno]"]
MATRICULA = "[Matrícula]"
GRUPO = "[Grupo] - 9.º cuatrimestre"
LUGAR_FECHA = "[Ciudad, Estado], noviembre de 2026"
LOGO = RAIZ / "informe" / "logo.png"        # opcional: si existe se coloca en la portada

DOCENTE = "M.C.C. Emmanuel Martinez Hernandez"
REPOSITORIO = "https://github.com/AndyyVasquez/ProyectoParciall2_EDBDD"
