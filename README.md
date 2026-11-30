<<<<<<< HEAD
# Proyecto Parcial 2 · Extracción de Conocimiento en Bases de Datos

**Docente:** M.C.C. Emmanuel Martinez Hernandez

Este proyecto en Python aplica el proceso completo de extracción de conocimiento (KDD) a tres bases de datos SQLite:

| Base de datos | Problema | Variable objetivo |
|---|---|---|
| `fintech_fraud.db` | Detección de fraude en transacciones con tarjeta | `is_fraud` (binaria, ~6.1 % positivos, ~1.5 % de etiquetas invertidas a propósito) |
| `ecommerce_churn_ltv.db` | Riesgo de abandono (*churn*) de usuarios de e-commerce | `riesgo_abandono` (0 = Bajo, 1 = Medio, 2 = Alto) |
| `smart_grid_energy.db` | Estabilidad de la red eléctrica en subestaciones inteligentes | `estado_carga` construido en el ETL (0 = Nominal, 1 = Elevada, 2 = Sobrecarga crítica) |

El entregable final es el informe PDF `informe/Proyecto_Parcial_2_ECBD.pdf`, que se genera automáticamente.

---

## 1. Estructura del repositorio

```
ProyectoParcial2/
├── main.py                    # Punto de entrada (ejecuta todas las fases o una sola)
├── requirements.txt
├── README.md
├── src/
│   ├── config.py              # Rutas, semillas, tamaños de muestra, hiperparámetros y datos de portada
│   ├── utils.py               # Registro de figuras numeradas, guardado de métricas/tablas
│   ├── etl.py                 # FASE 1: ETL
│   ├── caracterizacion.py     # FASE 2: Caracterización de variables
│   ├── modelos.py             # FASE 3: LR, XGBoost y Red Neuronal (backpropagation por épocas)
│   ├── caso_fraude.py         # Preguntas A1, A2, A3
│   ├── caso_churn.py          # Preguntas B1, B2, B3
│   ├── caso_red.py            # Preguntas C1, C2, C3
│   ├── informe_pdf.py         # Portada, índice, introducción, metodología, repositorio
│   └── informe_resultados.py  # Resultados y conclusiones del informe
├── resultados/
│   ├── figuras/               # Todas las gráficas (PNG) + manifiestos para numerarlas
│   ├── tablas/                # Tablas de resultados (CSV)
│   └── metricas/              # Métricas de cada fase (JSON)
├── informe/
│   └── Proyecto_Parcial_2_ECBD.pdf
└── data_limpia/               # (generado, no versionado) datos limpios en Parquet
```

> Las bases `.db` **no se incluyen** en el repositorio porque superan el límite de 100 MB por archivo de GitHub.
> Colócalas en la raíz del proyecto o en una carpeta `data/`.

## 2. Instalación

Requiere Python 3.10 o superior (probado con Python 3.13).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## 3. Ejecución

```bash
python main.py                 # Todo: ETL -> Fase 2 -> casos A, B, C -> informe PDF
python main.py etl             # Solo Fase 1
python main.py fase2           # Solo Fase 2
python main.py fraude          # Solo caso A (requiere haber corrido el ETL)
python main.py churn red       # Casos B y C
python main.py informe         # Regenera el PDF con los resultados guardados
```

Tiempo aproximado en una laptop de 12 hilos: ETL ~1 min, Fase 2 ~1 min, cada caso 15-40 min
(la mayor parte es la Red Neuronal, que se entrena época por época).

Para personalizar la portada del PDF, edita la sección *Datos de la portada* en `src/config.py`
(institución, carrera, nombre, matrícula, grupo, fecha; opcionalmente coloca un `informe/logo.png`)
y ejecuta `python main.py informe`.

## 4. Fases del proyecto

### Fase 1 · ETL (`src/etl.py`)

Problemas de calidad detectados en el perfilado y su tratamiento:

| Problema | Ejemplo | Tratamiento |
|---|---|---|
| Registros duplicados | 84,000 transacciones, 90,000 lecturas repetidas | `drop_duplicates` por identificador |
| Valores centinela | `-999`, `-50`, `999999.9` en montos, voltajes, temperaturas… | Fuera del rango físico/lógico → `NaN` |
| Categorías inconsistentes | `"  masivo "` vs `"Masivo"` | `strip` + minúsculas → forma canónica; nulos → `"Desconocido"` |
| Tipo incorrecto | `voltaje_v` como texto, a veces `"221.4 V"` | Quitar unidad y convertir a número |
| Nulos (~6 %) | ingreso, score, temperatura… | Imputación por mediana **ajustada solo en entrenamiento** |

Integración e ingeniería de variables:
- **Fraude:** transacciones + clientes + comercios; hora, día, madrugada (01-05 h), fin de semana, log del monto,
  número de transacciones y monto medio del cliente, razón monto/media, minutos desde la transacción previa, volumen del
  comercio, indicador de MCC de alto riesgo.
- **Abandono:** agregados por usuario de sesiones (`duracion_promedio_sesion`, `tasa_rebote`, páginas, SO principal) y
  órdenes (`dias_envio`, `tasa_devoluciones`, gasto, ticket, calificación).
- **Red eléctrica:** lecturas + subestaciones (zona oficial, capacidad, año) + clima promedio por zona-hora.
  Como la base no tiene etiqueta, se define `estado_carga` con el consumo: `< 150 kWh` nominal, `150–200 kWh` elevada,
  `≥ 200 kWh` sobrecarga crítica. El consumo **no** se usa como entrada del modelo.

### Fase 2 · Caracterización (`src/caracterizacion.py`)

Estadística descriptiva, balance de clases, distribuciones por clase, tasas por categoría y matrices de correlación de
Spearman para cada base.

### Fase 3 · Entrenamiento, épocas y resultados (`src/modelos.py`)

| Modelo | Configuración | Criterio de convergencia |
|---|---|---|
| Regresión Logística | lbfgs, L2, `max_iter = 300` | Rango solicitado 150–300 iteraciones; se traza la pérdida con 5…300 iteraciones |
| XGBoost Classifier | `n_estimators = 1000`, `learning_rate = 0.05`, `max_depth = 6` | Techo de 1,000 árboles con parada temprana (50 rondas sin mejora en validación) |
| Red Neuronal (MLP) | capas (128, 64, 32), ReLU, Adam, lote 1024 | Backpropagation por épocas; **mínimo 50 épocas**, luego paciencia de 15 sobre `val_loss`; se restauran los pesos óptimos |

Datos: muestra estratificada por caso (600 k transacciones, 400 k usuarios, 600 k lecturas) dividida 70 / 15 / 15
(entrenamiento / validación / prueba). La validación decide la parada temprana y los umbrales; la prueba solo se usa
para reportar.

## 5. Preguntas analíticas

| Caso | Pregunta | Dónde se resuelve |
|---|---|---|
| A1 | Umbral que capture ≥ 80 % del fraude con FPR < 1.5 % | `caso_fraude.analizar_umbral` |
| A2 | Mejora de PR-AUC (LR → XGBoost / Red) e interacciones que la explican (SHAP) | `caso_fraude.interacciones_shap` |
| A3 | Época en que la red empieza a sobreajustar el ruido de etiqueta | `modelos.detectar_divergencia` |
| B1 | Variables que separan Riesgo Medio de Riesgo Alto | `caso_churn.b1_transicion` |
| B2 | Varianza de 5 CP y degradación del Macro F1 de LR vs XGBoost | `caso_churn.ejecutar` (bloque B2) |
| B3 | Canal con más falsos negativos en abandono alto | `caso_churn.ejecutar` (bloque B3) |
| C1 | Recall/precisión de la red en sobrecarga crítica con T > 30 °C en zonas industriales | `caso_red.ejecutar` (bloque C1) |
| C2 | Combinación física que explica la separación nominal/elevada en el PCA | `caso_red.ejecutar` (bloque C2) |
| C3 | Subestaciones anteriores a 2005: ¿más error o más eventos críticos? | `caso_red.ejecutar` (bloque C3) |

Las respuestas numéricas completas, con sus figuras y tablas numeradas, están en el informe PDF.

## 6. Resumen de resultados

**Desempeño en prueba**

| Caso | Regresión Logística | XGBoost | Red Neuronal |
|---|---|---|---|
| Fraude (PR-AUC / ROC-AUC) | 0.219 / 0.716 | 0.219 / 0.717 | 0.219 / 0.713 |
| Abandono (Macro F1) | 0.850 | **0.868** | 0.866 |
| Red eléctrica (Macro F1) | 0.686 | 0.737 | **0.740** |

**Convergencia**

| Caso | LR (iteraciones usadas / 300) | XGBoost (árbol óptimo / construidos, techo 1,000) | Red (época óptima / entrenadas, mín. 50) |
|---|---|---|---|
| Fraude | 20 | 94 / 144 | 2 / 50 |
| Abandono | 28 | 667 / 717 | 11 / 50 |
| Red eléctrica | 18 | 488 / 538 | 32 / 50 |

**Respuestas principales**

- **A1:** ningún umbral logra recall ≥ 80 % con FPR < 1.5 %. El mejor compromiso es la Red Neuronal con umbral **0.26**: 14.8 % de recall y 1.5 % de FPR. Con 0.65 o 0.82 se captura apenas ~1 % o ~0 % del fraude. Además, el ~1.5 % de etiquetas invertidas hace que ~23 % de las etiquetas de fraude sean ruido.
- **A2:** la mejora de PR-AUC es **nula** (−0.0003 con XGBoost y −0.0007 con la Red). El riesgo es aditivo en log-odds (PIN, madrugada, monto): la LR reproduce la tasa real de cada combinación de monto alto + madrugada + MCC, y el MCC por sí solo no aporta señal.
- **A3:** la val_loss mínima ocurre en la **época 2** y la divergencia entre train_loss y val_loss empieza en la **época 3**.
- **B1:** entre las cuatro variables, `dias_envio` es la que mejor separa Medio de Alto (AUC 0.751), seguida de `duracion_promedio_sesion`, `tasa_rebote` y `tasa_devoluciones`. El bloque logístico supera al de navegación (AUC 0.758 vs 0.738), y las cuatro juntas llegan a 0.823.
- **B2:** los 5 primeros CP explican el **60.2 %** de la varianza. El Macro F1 baja 0.037 en LR (−4.4 %) y 0.038 en XGBoost (−4.3 %).
- **B3:** **Orgánico** (17.1 %) y Paid_Search (16.8 %) tienen la mayor tasa de falsos negativos en abandono alto; Social_Ads tiene la menor (10.5 %).
- **C1:** en zonas industriales con T > 30 °C la Red Neuronal tiene recall de **54.0 %** y precisión de **78.0 %**. Con umbral de clase 2 = 0.35 pasa a 64.4 % / 67.6 %.
- **C2:** las 4 variables físicas casi no están correlacionadas, así que el PCA queda degenerado. La separación nominal/elevada la domina **corriente_a** (75 % del peso; AUC 0.88), seguida de la temperatura y el factor de potencia. El voltaje casi no aporta.
- **C3:** las subestaciones anteriores a 2005 tienen 4.80 % de eventos críticos frente a 5.05 % de las modernas. Por zona son prácticamente iguales y la tasa de error es similar. La antigüedad **no** es un factor de vulnerabilidad relevante.

## 7. Reproducibilidad

- Semilla global `42` (`src/config.py`) para muestreo, particiones y modelos.
- Todos los números del informe se leen de `resultados/metricas/*.json`; regenerar el PDF no requiere reentrenar.
- Librerías: pandas, pyarrow, numpy, scipy, scikit-learn, xgboost, matplotlib, reportlab.
=======
# ProyectoParciall2_EDBDD
>>>>>>> ab11b5423e516daaa1135b643a850fcc4c16dd3b
