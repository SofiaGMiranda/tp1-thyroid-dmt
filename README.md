# Predicción del diagnóstico de cáncer de tiroides — Proyecto Integrador (TP1 → TF1)

**Curso:** CC209 – Data Mining Tools (UPC) · **Docente:** Carlos Fernando Montoya Cubas · **NRC:** 17496 · **Grupo 2**
**Integrantes:** Gomez Rubina, Luis David (U20221C621) · Miranda Cárdenas, Sofía (U20191C439)

## Problema
¿Con qué capacidad se puede distinguir un diagnóstico **maligno** de uno **benigno** a partir de datos demográficos,
antecedentes, perfil hormonal (TSH, T3, T4) y tamaño del nódulo, y qué factores aportan esa capacidad?

- **Tipo:** clasificación binaria supervisada (`Diagnosis`: Benign / Malignant), clases desbalanceadas (23.3 % malignos).
- **Unidad de análisis:** un paciente con nódulo tiroideo.
- **Uso previsto:** herramienta de priorización (triaje) para estudios confirmatorios, no de diagnóstico.
- **Criterio de utilidad:** que el modelo supere a un baseline trivial (Dummy) y a la regla de dominio (`Risk = High`),
  y que su comportamiento sea explicable.

## Datos
- **Fuente:** Kaggle – *Thyroid Cancer Risk Dataset*, publicado por Bhargav Chirumamilla (2025), archivo `thyroid_cancer_risk_data.csv`.
  - URL: https://www.kaggle.com/datasets/bhargavchirumamilla/thyroid-cancer-risk-dataset
  - Licencia: la página no declara una licencia explícita en sus metadatos públicos; el dataset se usa solo con fines académicos y citando la fuente.
- 212 691 pacientes × 17 variables. Sin faltantes ni duplicados.
- **Limitación principal:** el dataset presenta señales claras de ser sintético (distribuciones uniformes, hormonas sin
  correlación entre sí, misma composición étnica en todos los países). En el TF1 se sumó más evidencia (ver
  [Conclusiones](#conclusiones-y-limitaciones)). Los resultados no deben extrapolarse a pacientes reales.

---

## Resultado final (TF1) — conjunto de test, evaluado una vez

| Modelo | Recall (Malig.) | Precisión | F1 | Especificidad | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline: Dummy estratificado | 0.240 | 0.241 | 0.240 | 0.771 | 0.505 | 0.235 |
| Baseline: regla de dominio `Risk = High` | 0.457 | 0.703 | 0.554 | 0.941 | 0.696 | 0.466 |
| **HistGradientBoosting (umbral 0.5) — FINAL** | **0.457** | **0.703** | **0.554** | **0.941** | **0.700** | **0.506** |
| HistGradientBoosting (umbral 0.153, recall ≥ 0.80) — descartado | 0.800 | 0.271 | 0.405 | 0.349 | 0.700 | 0.506 |

**Lectura:** el modelo final mejora claramente frente al Dummy, pero frente a la regla de dominio solo mejora el
**ordenamiento** (PR-AUC 0.506 vs 0.466). Su **decisión** a umbral 0.5 coincide en el **100 %** de los pacientes de test
con la regla `Risk = High`, aunque `Thyroid_Cancer_Risk` no se usa como variable: el modelo reconstruye esa regla a
partir de los factores de riesgo. Marca como prioridad alta al ~15 % de los pacientes, de los cuales ~70 % son malignos
(3 veces la tasa base). Archivos: `reports/metricas_test.csv`, `reports/figures/15_matriz_confusion_test.png`.

---

## Evolución respecto al TP1

| Elemento | TP1 | TF1 | Motivo del cambio |
|---|---|---|---|
| Preparación | Limpieza determinista + `Pipeline`/`ColumnTransformer` ajustado en train | Sin cambios | Las decisiones del TP1 siguen siendo válidas; no apareció evidencia nueva que justificara cambiarlas. |
| Variables | 14 predictores; se excluye `Thyroid_Cancer_Risk` | Mismos 14 predictores | SHAP y el análisis de errores muestran que el modelo **reconstruye** `Risk = High` desde los factores: la exclusión evitó la fuga directa, pero no aporta información nueva. Se documenta en lugar de forzar cambios. |
| Modelo(s) | LR, RF y HGB con hiperparámetros fijos | Búsqueda con Optuna: 70 configuraciones (LR 15, RF 15, HGB 40). **Final: HGB** | RF y HGB empatan dentro de 1 desvío (CV PR-AUC 0.502 ± 0.005 vs 0.500 ± 0.004); se elige el más simple y liviano (HGB 0.5 MB vs RF 121 MB). |
| Validación | Split 70/15/15 + CV de 5 folds | CV estratificada de 5 folds dentro de cada trial de Optuna (con *pruning*) solo sobre train; validación para elegir modelo y umbral; **test usado al final** | Comparación más rigurosa y trazable; el test queda libre de decisiones. |
| Métricas | Recall, precisión, F1, ROC-AUC, PR-AUC en validación a umbral 0.5 | Las mismas + **análisis de umbral**, evaluación en test e **intervalos de confianza (Wilson)** por segmento | Medir el costo real del triaje y separar evidencia de ruido. |
| Umbral | 0.5 implícito | 0.5 **justificado**. Se probó el criterio recall ≥ 0.80 y se descartó | La curva recall/precisión tiene forma de escalón: para llegar a recall 0.80 hay que marcar al 68 % de los pacientes con precisión 0.27 (tasa base 0.23). |
| Técnica adicional | — | KMeans + PCA | Responder si existen subpoblaciones con comportamiento distinto. Resultado: no hay estructura de grupos. |
| Interpretabilidad | Coeficientes de LR | SHAP (global y local) + permutation importance como control | Explicar el modelo final (de árboles) y verificar que la lectura sea robusta. |
| Análisis de errores | — | FN/FP, desempeño por segmento con IC 95 %, perfiles de error | Requisito del TF1; explica por qué el modelo falla. |
| Trazabilidad | — | MLflow + `reports/experimentos_trials.csv` | Poder identificar qué configuración produjo cada resultado. |
| Despliegue | — | App Streamlit (formulario, lote CSV, explicación SHAP) | Usar el modelo fuera del notebook. |

---

## Resultados por bloque del TF1

### 1. Experimentación sistemática (Optuna + MLflow)
Optimización de **PR-AUC** (independiente del umbral, adecuada al desbalance) con CV estratificada de 5 folds sobre
train; muestreador TPE (semilla 42) y `MedianPruner`. Cada trial queda registrado en MLflow.

| Modelo | Trials (completos/podados) | CV PR-AUC | Val PR-AUC | Val ROC-AUC |
|---|---|---|---|---|
| Regresión Logística | 14 / 1 | 0.434 ± 0.004 | 0.438 | 0.671 |
| Random Forest | 13 / 2 | 0.502 ± 0.005 | 0.501 | 0.693 |
| HistGradientBoosting | 29 / 11 | 0.500 ± 0.004 | 0.507 | 0.703 |

- La CV y la validación coinciden, así que no hay sobreajuste a la CV.
- **El ajuste no mejora lo obtenido en el TP1** (HGB: 0.500 → 0.507 en validación). Con 40 configuraciones, esto indica
  que el límite está en los datos, no en los hiperparámetros.
- Las mejores configuraciones están en `reports/experimentos_resumen.csv` y todas las configuraciones en
  `reports/experimentos_trials.csv`.

### 2. Técnica adicional: KMeans + PCA
- **Pregunta:** ¿hay grupos de pacientes con perfiles distintos?
- **Silhouette entre 0.078 y 0.091 para k = 2…8**, sin codo en la inercia: **no hay estructura de grupos**. Con k = 2,
  KMeans solo separa por edad (70.7 vs 33.2 años) y la tasa de malignidad es igual en ambos grupos (23.3 % vs 23.2 %).
- **PCA:** benignos y malignos se superponen por completo en 2D, y hacen falta 12 de 27 componentes para llegar al 80 %
  de varianza. Hay 5 componentes con ~12.6 % cada una, que son las 5 variables numéricas, independientes entre sí.
- **Conclusión:** es evidencia de por qué ningún modelo supera ROC-AUC ≈ 0.70. Figuras 11–13.

### 3. Interpretabilidad (SHAP + permutation importance)
| Variable | SHAP medio | Permutation (caída de PR-AUC) |
|---|---|---|
| Etnia | 0.364 | 0.172 |
| Antecedentes familiares | 0.233 | 0.125 |
| País | 0.186 | 0.089 |
| Deficiencia de yodo | 0.169 | 0.082 |
| Exposición a radiación | 0.127 | 0.071 |
| Edad, TSH, T3, T4, nódulo, tabaco, obesidad, diabetes, género | < 0.006 | ≈ 0 (dentro del ruido) |

- Ambos métodos coinciden **exactamente en los 6 primeros puestos**. La correlación de Spearman global (0.72) solo baja por
  el orden de las variables sin efecto.
- Factores que **suben** el riesgo: etnia asiática o africana, India, antecedentes familiares, radiación y deficiencia de yodo.
- **Caso local:** el falso positivo con mayor probabilidad tiene **el mismo perfil** que el verdadero positivo más
  seguro (radiación + etnia africana). Con estas variables, ese error es irreducible.
- **Precauciones:** SHAP explica el **modelo**, no causalidad. Que el tamaño del nódulo y la TSH no influyan **no es
  coherente con la práctica clínica**, lo que refuerza la hipótesis de datos sintéticos. Figuras 16–19.

### 4. Análisis de errores (test)
- **Distribución de probabilidades:** hay dos niveles, ~0.15 y ~0.70. La mitad de los malignos recibe la misma
  probabilidad que los benignos (mediana 0.162 vs 0.154).
- **Desempeño por segmento (con IC 95 %), respaldado por evidencia:**
  - Recall **menor** en etnia caucásica (0.18), hispana (0.20) y de Medio Oriente (0.19), en todos los países salvo India,
    y sin antecedentes familiares (0.29).
  - Recall **mayor** en etnia asiática (0.72), India (0.70) y con antecedentes familiares (0.69), pero esos grupos tienen
    2–3 veces más falsos positivos.
  - El recall crece con el número de factores de riesgo: 0 → **0.00**, 1 → 0.37, 2 → 0.58, 3 → 0.69 y 4+ → 0.76.
  - **Sin diferencias** por edad, género, tamaño del nódulo ni segmento de KMeans.
- **Perfiles de error:** los malignos no detectados se diferencian de los detectados **solo** en los factores categóricos
  (−40 p.p. de antecedentes familiares, −38 p.p. de etnia asiática). En las variables numéricas la diferencia es nula
  (|SMD| < 0.05).
- **Hipótesis confirmada:** los **963 malignos sin ningún factor de riesgo** (13 % de los malignos) tienen recall 0.
- **Evidencia vs especulación:** es evidencia que los errores están determinados por los factores categóricos. Es una
  hipótesis razonable que el diagnóstico se generó con una regla probabilística sobre esos factores, lo que haría
  irreducible buena parte del error. Es especulación, no verificable con estos datos, si el nódulo o la TSH ayudarían
  con datos reales. Figuras 20–23.

### 5. Modelo final y umbral
- **Selección:** mejor CV PR-AUC, y si otro modelo queda dentro de 1 desvío, se elige el más simple → HGB.
- **Umbral analizado en validación** (`reports/umbral_validacion.csv`, figura 14):

| Criterio | Umbral | Recall | Precisión | % marcados | FP por cada VP |
|---|---|---|---|---|---|
| **0.5 (elegido)** | 0.500 | 0.453 | 0.701 | 15.1 % | 0.43 |
| Recall ≥ 0.80 (descartado) | 0.153 | 0.800 | 0.273 | 68.1 % | 2.66 |
| Máximo F2 | 0.125 | 1.000 | 0.233 | 100 % | 3.30 |

- **Transparencia sobre el test:** el criterio inicial era recall ≥ 0.80. Se revisó al observar en **validación** que,
  con ese criterio, el umbral cae dentro del nivel bajo de probabilidad, donde el modelo casi no ordena. El test se
  evaluó con ambos umbrales y los dos resultados se reportan.

### 6. Aplicación (Streamlit)
`app/app.py`: formulario de un paciente (probabilidad, decisión, barra con el umbral y los factores SHAP que más
influyeron), priorización de un lote desde CSV con descarga de resultados, umbral ajustable y pestaña con la
arquitectura y las limitaciones. Funciona sin conexión a internet. Archivo de ejemplo: `data/processed/ejemplo_lote_prueba.csv`.

### 7. Arquitectura
![Arquitectura](reports/figures/24_arquitectura.png)

---

## Cómo ejecutar
Probado con **Python 3.13** en Windows. Todo es reproducible con `RANDOM_STATE = 42` (`src/config.py`).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

### Usar la aplicación (solo necesita el modelo incluido en `models/`)
```bash
streamlit run app/app.py
```

### Reproducir el análisis completo (desde la raíz del repositorio)
| Paso | Comando | Genera | Tiempo aprox. |
|---|---|---|---|
| TP1 (baseline y modelos preliminares) | `python -m src.train` | `reports/metricas_validacion.csv` | 1–2 min |
| 1. Experimentación | `python -m src.experiment` (`--quick` para una prueba) | `mlflow.db`, `models/best_*.joblib`, `reports/experimentos_resumen.csv` | 1–1.5 h |
| 1b. Exportar trials | `python -m src.export_trials` | `reports/experimentos_trials.csv` | segundos |
| 2. Segmentación | `python -m src.segments` | figuras 11–13, `models/segmenter.joblib`, CSV de segmentos | 2–3 min |
| 5. Modelo final y test | `python -m src.finalize` | `models/final_model.joblib`, `final_meta.json`, figuras 14–15, `metricas_test.csv` | < 1 min |
| 3. Interpretabilidad | `python -m src.interpret` | figuras 16–19, `importancia_variables.csv` | 1–2 min |
| 4. Análisis de errores | `python -m src.errors` | figuras 20–23, CSV de errores | segundos |
| 7. Diagrama | `python -m src.diagram` | figura 24 | segundos |

Para ver los experimentos en MLflow: `mlflow ui --backend-store-uri sqlite:///mlflow.db` → http://127.0.0.1:5000

## Estructura
```
tp1-thyroid-dmt/
├── app/
│   └── app.py                # Aplicación Streamlit (TF1)
├── .streamlit/config.toml    # Tema visual de la app
├── data/
│   ├── raw/                  # CSV original (no se modifica)
│   └── processed/            # Ejemplo de lote para la app (predicciones de test: se regeneran)
├── notebooks/
│   ├── 01_TP1_thyroid.ipynb  # Notebook ejecutado del TP1
│   └── build_notebook.py     # Script que genera el notebook
├── src/
│   ├── config.py             # Rutas, semilla, columnas, rangos válidos
│   ├── data.py               # Carga, reporte de calidad, limpieza, split 70/15/15
│   ├── features.py           # ColumnTransformer (numéricas / categóricas)
│   ├── models.py             # Baseline y modelos preliminares del TP1
│   ├── evaluate.py           # Métricas
│   ├── train.py              # TP1: entrena y evalúa en validación
│   ├── experiment.py         # TF1: Optuna + MLflow
│   ├── export_trials.py      # TF1: exporta los trials de MLflow a CSV
│   ├── segments.py           # TF1: KMeans + PCA
│   ├── finalize.py           # TF1: modelo final, umbral y test
│   ├── interpret.py          # TF1: SHAP + permutation importance
│   ├── errors.py             # TF1: análisis de errores
│   └── diagram.py            # TF1: diagrama de arquitectura
├── models/
│   ├── final_model.joblib    # Pipeline final (preprocesamiento + HGB) usado por la app
│   ├── final_meta.json       # Umbral, hiperparámetros, run de MLflow y métricas de test
│   └── segmenter.joblib      # Preprocesamiento + KMeans
├── reports/
│   ├── figures/              # Figuras 01–10 (TP1) y 11–24 (TF1)
│   └── *.csv                 # Métricas, experimentos, importancia, errores
├── requirements.txt
└── README.md
```

## Decisiones clave
- **Objetivo:** `Diagnosis`. `Thyroid_Cancer_Risk` se **excluye** como predictor (puntaje precalculado de origen desconocido,
  redundante y con posible fuga de información) y se usa como **regla baseline del dominio**.
- **Split:** estratificado 70/15/15. Optimización y CV solo sobre train; validación para elegir modelo y umbral; test al final.
- **Preprocesamiento:** dentro de `Pipeline`/`ColumnTransformer` y ajustado solo con train (también en cada fold de la CV).
- **Métricas:** recall, precisión y F1 de *Malignant*, ROC-AUC y PR-AUC (no accuracy, por el desbalance). PR-AUC como métrica de optimización.

## Matriz de decisiones de herramientas
| Necesidad | Herramienta elegida | Alternativa considerada | Justificación |
|---|---|---|---|
| EDA | pandas + matplotlib/seaborn + scipy | ydata-profiling | Gráficos orientados a preguntas concretas y pruebas estadísticas (χ², Mann-Whitney, Cramér's V) en lugar de un reporte automático. |
| Preparación | scikit-learn `Pipeline` + `ColumnTransformer` | Transformaciones manuales con pandas | Las transformaciones se ajustan solo con train (evita leakage) y viajan junto al modelo hasta la app. |
| Modelamiento | LR, RF y **HistGradientBoosting (final)** | XGBoost / LightGBM | HGB rinde igual que RF con un artefacto unas 230 veces más liviano y sin dependencias extra. XGBoost/LightGBM no aportarían: el límite está en los datos. |
| Experimentación | **Optuna** (TPE + MedianPruner) + **MLflow** (SQLite) | GridSearchCV / Weights & Biases | Optuna explora 6 hiperparámetros con menos trials y poda configuraciones malas (14 de 70). MLflow funciona en local, sin cuenta externa. |
| Técnica adicional | **KMeans + PCA** (scikit-learn) | UMAP / k-prototypes | Responden si existen subpoblaciones. Con silhouette ≈ 0.08 no hay grupos, y UMAP no cambiaría esa conclusión. |
| Interpretabilidad | **SHAP** (TreeExplainer) + permutation importance | LIME | TreeExplainer es exacto para árboles y da explicaciones globales y locales. Permutation sirve como control independiente. |
| Análisis de errores | pandas + IC de Wilson | Bootstrap | Intervalos cerrados y baratos para proporciones por segmento, suficientes para separar evidencia de ruido. |
| Despliegue | **Streamlit** | FastAPI | Demo interactiva sin frontend aparte y sin conexión a internet. Una API REST no aporta al objetivo de la demostración. |

---

## Conclusiones y limitaciones

**¿Qué puede concluirse?**
- Con estas variables se puede **priorizar** pacientes: el grupo marcado (~15 %) tiene ~70 % de malignos, 3 veces la tasa base.
- La capacidad discriminativa es **moderada** (ROC-AUC 0.70, PR-AUC 0.51) y **estable**: CV, validación y test coinciden.
- Toda la señal proviene de **cinco factores categóricos**: etnia, país, antecedentes familiares, radiación y deficiencia de yodo.
- La regla de dominio `Risk = High` ya captura la decisión: el modelo solo agrega un mejor ordenamiento.

**¿Qué no puede concluirse?**
- Que el modelo funcione con **pacientes reales**: el dataset muestra fuertes señales de ser sintético.
- Ninguna relación **causal**: que la etnia pese mucho no significa que cause cáncer.
- Que el tamaño del nódulo o las hormonas sean irrelevantes en la clínica: solo lo son **en este dataset**.

**Principales limitaciones**
- **Datos:** variables independientes con distribuciones uniformes, composición étnica idéntica entre países, y hormonas
  y nódulo sin relación con el diagnóstico. No es coherente con datos clínicos.
- **Modelo:** solo produce dos niveles efectivos de probabilidad. Los malignos sin factores de riesgo (13 %) **nunca** se
  detectan, y no se puede llegar a un recall alto con un costo razonable.

**Riesgos fuera del contexto analizado**
- **Sesgo por etnia y país:** la prioridad dependería del origen del paciente, por ejemplo con recall 0.18 en etnia
  caucásica frente a 0.72 en asiática.
- **Falsa tranquilidad:** un "prioridad estándar" no descarta malignidad, ya que la mitad de los malignos lo recibe.
- Usarlo como herramienta de **diagnóstico**, que no es su propósito.

**Trabajo futuro**
- Validar con **datos clínicos reales** (por ejemplo, clasificación ecográfica TI-RADS, citología o histopatología).
- Incorporar variables con valor clínico conocido, como las características ecográficas del nódulo.
- Evaluar **equidad** (*fairness*) por etnia y país antes de cualquier uso, y calibrar las probabilidades.
- Con datos reales, revisar la exclusión de `Thyroid_Cancer_Risk` y el criterio de umbral según la capacidad real del servicio.


## DATA MINING TOOLS 2026
