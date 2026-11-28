"""Aplicación Streamlit (TF1): priorización de pacientes para estudio confirmatorio.

Flujo: Usuario → formulario / CSV → Pipeline (preprocesamiento + modelo) →
probabilidad de malignidad → decisión con el umbral elegido → explicación SHAP.

Ejecutar (desde la raíz del repositorio, con el .venv activo):
    streamlit run app/app.py

Funciona sin conexión a internet: solo necesita el modelo en models/.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

FINAL_MODEL = C.MODELS_DIR / "final_model.joblib"
FINAL_META = C.MODELS_DIR / "final_meta.json"
FALLBACK_MODEL = C.MODELS_DIR / "best_hgb.joblib"
BASE_RATE = 0.233  # proporción de malignos en el dataset

# Etiquetas en español (los valores internos del modelo no cambian)
ES = {
    "Yes": "Sí", "No": "No", "Female": "Femenino", "Male": "Masculino",
    "Brazil": "Brasil", "China": "China", "Germany": "Alemania", "India": "India",
    "Japan": "Japón", "Nigeria": "Nigeria", "Russia": "Rusia",
    "South Korea": "Corea del Sur", "UK": "Reino Unido", "USA": "Estados Unidos",
    "African": "Africana", "Asian": "Asiática", "Caucasian": "Caucásica",
    "Hispanic": "Hispana", "Middle Eastern": "Medio Oriente",
}
VAR_ES = {
    "Age": "Edad", "Gender": "Género", "Country": "País", "Ethnicity": "Etnia",
    "Family_History": "Antecedentes familiares", "Radiation_Exposure": "Exposición a radiación",
    "Iodine_Deficiency": "Deficiencia de yodo", "Smoking": "Fumador", "Obesity": "Obesidad",
    "Diabetes": "Diabetes", "TSH_Level": "TSH", "T3_Level": "T3", "T4_Level": "T4",
    "Nodule_Size": "Tamaño del nódulo",
}


def es(v):
    return ES.get(v, v)


st.set_page_config(page_title="Triaje de nódulo tiroideo", page_icon="🩺", layout="wide")

st.html("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {
  background: linear-gradient(120deg, #0F766E 0%, #115E59 55%, #134E4A 100%);
  color: #fff; border-radius: 18px; padding: 26px 30px; margin-bottom: 14px;
  box-shadow: 0 6px 20px rgba(15,118,110,.18);
}
.hero h1 {color:#fff; font-size: 1.9rem; margin: 0 0 6px 0; padding: 0;}
.hero p {color: #D1FAE5; margin: 0; font-size: .98rem;}
.hero .tag {display:inline-block; background: rgba(255,255,255,.16); color:#fff;
  border-radius: 999px; padding: 3px 12px; font-size: .78rem; margin-top: 12px; margin-right: 6px;}
.note {background:#FFF7ED; border:1px solid #FED7AA; color:#9A3412; border-radius:12px;
  padding:10px 14px; font-size:.86rem; margin-bottom: 18px;}
.result {background:#fff; border-radius:16px; padding:22px 26px; border:1px solid #E5E7EB;
  box-shadow: 0 4px 14px rgba(0,0,0,.05);}
.result.high {border-left: 8px solid #DC2626;}
.result.low {border-left: 8px solid #16A34A;}
.result .label {font-size:.8rem; text-transform:uppercase; letter-spacing:.06em; color:#6B7280;}
.result .prob {font-size: 2.6rem; font-weight: 800; line-height: 1.1;}
.result .decision {font-size: 1.25rem; font-weight: 700; margin-top: 4px;}
.high .prob, .high .decision {color:#B91C1C;}
.low .prob, .low .decision {color:#15803D;}
.gauge {position:relative; height:14px; border-radius:999px; margin:18px 0 6px 0;
  background: linear-gradient(90deg, #DCFCE7 0%, #FEF9C3 50%, #FEE2E2 100%);}
.gauge .fill {position:absolute; top:0; left:0; height:100%; border-radius:999px;}
.gauge .thr {position:absolute; top:-6px; width:2px; height:26px; background:#111827;}
.gauge-legend {display:flex; justify-content:space-between; font-size:.75rem; color:#6B7280;}
.chips {margin-top:14px;}
.chip {display:inline-block; border-radius:999px; padding:4px 12px; margin:4px 6px 0 0;
  font-size:.85rem; font-weight:600;}
.chip.up {background:#FEE2E2; color:#991B1B;}
.chip.down {background:#DCFCE7; color:#166534;}
.small {font-size:.8rem; color:#6B7280;}
div[data-testid="stMetric"] {background:#fff; border:1px solid #E5E7EB; border-radius:12px;
  padding:10px 12px;}
</style>
""")


# ---------------------------------------------------------------------------
# Carga del modelo (pipeline completo: preprocesamiento + clasificador)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    if FINAL_MODEL.exists():
        meta = json.loads(FINAL_META.read_text(encoding="utf-8")) if FINAL_META.exists() else {}
        return joblib.load(FINAL_MODEL), meta, FINAL_MODEL.name
    if FALLBACK_MODEL.exists():
        return joblib.load(FALLBACK_MODEL), {"umbral": 0.5}, FALLBACK_MODEL.name
    return None, {}, None


@st.cache_resource
def load_explainer(_pipe):
    """Explicador SHAP para modelos de árboles (None si no aplica)."""
    try:
        import shap
        return shap.TreeExplainer(_pipe.named_steps["model"])
    except Exception:
        return None


def input_schema(pipe):
    """Categorías y valores por defecto tomados del propio pipeline ajustado
    (lo que vio en train), así la app no necesita el dataset."""
    prep = pipe.named_steps["prep"]
    cat_pipe = prep.named_transformers_["cat"]
    num_pipe = prep.named_transformers_["num"]
    categories = dict(zip(C.CATEGORICAL_COLS,
                          [list(c) for c in cat_pipe.named_steps["onehot"].categories_]))
    medians = dict(zip(C.NUMERIC_COLS, num_pipe.named_steps["imputer"].statistics_))
    return categories, medians


def explain_row(pipe, explainer, row):
    """Contribución SHAP de cada variable original (suma de sus columnas One-Hot)."""
    if explainer is None:
        return None
    prep = pipe.named_steps["prep"]
    names = prep.get_feature_names_out()
    vals = np.asarray(explainer.shap_values(prep.transform(row)))
    vals = vals[..., 1] if vals.ndim == 3 else vals
    contrib = {}
    for n, v in zip(names, vals[0]):
        var = next((c for c in C.FEATURES if n == c or n.startswith(c + "_")), n)
        contrib[var] = contrib.get(var, 0.0) + float(v)
    return pd.Series(contrib).sort_values(key=np.abs, ascending=False)


def result_card(p, thr, contrib, row):
    high = p >= thr
    cls = "high" if high else "low"
    decision = ("🔴 Prioridad ALTA para estudio confirmatorio" if high
                else "🟢 Prioridad estándar")
    color = "#DC2626" if high else "#16A34A"
    chips = ""
    if contrib is not None:
        for var, v in contrib.items():
            if abs(v) < 0.03:
                continue
            val = row.iloc[0][var]
            shown = es(val) if isinstance(val, str) else f"{val:g}"
            arrow, kind = ("↑", "up") if v > 0 else ("↓", "down")
            chips += f'<span class="chip {kind}">{arrow} {VAR_ES.get(var, var)}: {shown}</span>'
    chips_html = (f'<div class="chips"><div class="label">Qué empujó la estimación (SHAP)</div>'
                  f'{chips or "<span class=small>Ningún factor destacado: el paciente queda cerca del promedio.</span>"}</div>')
    st.html(f"""
    <div class="result {cls}">
      <div class="label">Probabilidad estimada de malignidad</div>
      <div class="prob">{p:.1%}</div>
      <div class="decision">{decision}</div>
      <div class="gauge">
        <div class="fill" style="width:{p*100:.1f}%; background:{color}; opacity:.85"></div>
        <div class="thr" style="left:{thr*100:.1f}%"></div>
      </div>
      <div class="gauge-legend"><span>0 %</span><span>umbral {thr:.0%}</span><span>100 %</span></div>
      <div class="small" style="margin-top:8px">
        {p/BASE_RATE:.1f}× la tasa base de malignos del dataset ({BASE_RATE:.0%}).
      </div>
      {chips_html}
    </div>""")


pipe, meta, model_name = load_model()
thr_default = float(meta.get("umbral", 0.5))

# ---------------------------------------------------------------------------
# Cabecera
# ---------------------------------------------------------------------------
st.html("""
<div class="hero">
  <h1>🩺 Priorización de pacientes con nódulo tiroideo</h1>
  <p>Estima la probabilidad de malignidad y sugiere qué pacientes priorizar para un estudio confirmatorio.</p>
  <span class="tag">Data Mining Tools · CC209</span><span class="tag">Grupo 2</span><span class="tag">Proyecto Integrador TF1</span>
</div>
<div class="note"><b>Herramienta académica de triaje, no de diagnóstico.</b>
El modelo se entrenó con un dataset público con señales de ser sintético; sus resultados no
deben usarse para decisiones clínicas reales.</div>
""")

if pipe is None:
    st.error("No se encontró un modelo entrenado en `models/`. Ejecutá primero "
             "`python -m src.experiment` y `python -m src.finalize`.")
    st.stop()

categories, medians = input_schema(pipe)
explainer = load_explainer(pipe)

with st.sidebar:
    st.markdown("### ⚙️ Modelo")
    st.caption(f"`{model_name}`" + (f" · {meta['modelo']}" if meta.get("modelo") else ""))
    mt = meta.get("metricas_test", {})
    if mt:
        a, b = st.columns(2)
        a.metric("Recall", f"{mt.get('Recall (Malignant)', 0):.2f}")
        b.metric("Precisión", f"{mt.get('Precision (Malignant)', 0):.2f}")
        a.metric("ROC-AUC", f"{mt.get('ROC-AUC', 0):.2f}")
        b.metric("PR-AUC", f"{mt.get('PR-AUC', 0):.2f}")
        st.caption("Métricas en el conjunto de test (clase maligna).")
    st.divider()
    st.markdown("### 🎚️ Umbral de decisión")
    thr = st.slider("Umbral", 0.05, 0.95, thr_default, 0.01, label_visibility="collapsed",
                    help="Probabilidad a partir de la cual se recomienda prioridad alta.")
    if abs(thr - thr_default) > 1e-9:
        st.info(f"Umbral recomendado por el equipo: **{thr_default:.2f}**")
    else:
        st.caption("Umbral recomendado por el equipo (centro de la meseta de la curva "
                   "recall/precisión en validación).")

tab_one, tab_batch, tab_info = st.tabs(["👤 Un paciente", "📄 Lote (CSV)", "ℹ️ Cómo funciona"])

# ---------------------------------------------------------------------------
# Pestaña 1: un paciente
# ---------------------------------------------------------------------------
with tab_one:
    with st.form("paciente", border=False):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1.container(border=True):
            st.markdown("#### 🧑 Demografía")
            age = st.number_input("Edad (años)", 0, 120, int(round(medians["Age"])))
            gender = st.selectbox("Género", categories["Gender"], format_func=es)
            country = st.selectbox("País", categories["Country"], format_func=es)
            ethnicity = st.selectbox("Etnia", categories["Ethnicity"], format_func=es)
        with c2.container(border=True):
            st.markdown("#### 📋 Antecedentes")
            binary = {}
            for col in ["Family_History", "Radiation_Exposure", "Iodine_Deficiency",
                        "Smoking", "Obesity", "Diabetes"]:
                binary[col] = st.radio(VAR_ES[col], categories[col], horizontal=True,
                                       format_func=es)
        with c3.container(border=True):
            st.markdown("#### 🧪 Laboratorio y ecografía")
            num = {}
            for col, label in [("TSH_Level", "TSH (mIU/L)"), ("T3_Level", "T3 (nmol/L)"),
                               ("T4_Level", "T4 (µg/dL)"),
                               ("Nodule_Size", "Tamaño del nódulo (cm)")]:
                lo, hi = C.VALID_RANGES[col]
                num[col] = st.number_input(label, float(lo), float(hi),
                                           round(float(medians[col]), 2), 0.1)
        submitted = st.form_submit_button("Calcular prioridad", type="primary",
                                          use_container_width=True)

    if submitted:
        row = pd.DataFrame([{"Age": age, "Gender": gender, "Country": country,
                             "Ethnicity": ethnicity, **binary, **num}])[C.FEATURES]
        p = float(pipe.predict_proba(row)[:, 1][0])
        result_card(p, thr, explain_row(pipe, explainer, row), row)
    else:
        st.caption("Completá los datos del paciente y presioná **Calcular prioridad**.")

# ---------------------------------------------------------------------------
# Pestaña 2: lote
# ---------------------------------------------------------------------------
with tab_batch:
    st.markdown("#### Priorizar una lista de pacientes")
    st.caption("Subí un CSV con las columnas del dataset original "
               f"({', '.join(C.FEATURES)}). Las columnas extra se ignoran. "
               "Ejemplo: `data/processed/ejemplo_lote_prueba.csv`.")
    up = st.file_uploader("Archivo CSV", type="csv", label_visibility="collapsed")
    if up is not None:
        df = pd.read_csv(up)
        missing = [c for c in C.FEATURES if c not in df.columns]
        if missing:
            st.error(f"Faltan columnas: {missing}")
        else:
            out = df.copy()
            out["prob_malignidad"] = pipe.predict_proba(df[C.FEATURES])[:, 1]
            out["prioridad"] = np.where(out["prob_malignidad"] >= thr, "🔴 ALTA", "🟢 estándar")
            out = out.sort_values("prob_malignidad", ascending=False)
            n_high = int((out["prob_malignidad"] >= thr).sum())
            a, b, c = st.columns(3)
            a.metric("Pacientes", len(out))
            b.metric("Prioridad ALTA", n_high)
            c.metric("% priorizados", f"{n_high / len(out):.0%}")
            first = ["prioridad", "prob_malignidad"]
            st.dataframe(
                out[first + [c for c in out.columns if c not in first]],
                width="stretch", height=420, hide_index=True,
                column_config={"prob_malignidad": st.column_config.ProgressColumn(
                    "Prob. malignidad", format="percent", min_value=0, max_value=1)})
            st.download_button("⬇️ Descargar resultados", out.to_csv(index=False).encode(),
                               "predicciones.csv", "text/csv")

# ---------------------------------------------------------------------------
# Pestaña 3: explicación
# ---------------------------------------------------------------------------
with tab_info:
    st.markdown("#### Flujo de la solución")
    st.graphviz_chart("""
    digraph {
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#E7F0EF", color="#0F766E",
            fontname="Helvetica", fontsize=11];
      edge [color="#0F766E"];
      U [label="Usuario"]; A [label="App Streamlit\\n(formulario / CSV)"];
      P [label="Preprocesamiento\\nimputación + One-Hot"];
      M [label="HistGradientBoosting"]; D [label="Probabilidad\\n+ umbral"];
      S [label="Explicación\\nSHAP"];
      U -> A -> P -> M -> D; M -> S;
    }""")
    st.markdown("""
- El preprocesamiento y el modelo están en **un solo Pipeline de scikit-learn**, ajustado solo
  con datos de entrenamiento: la app aplica exactamente las mismas transformaciones.
- La salida es una **probabilidad**; la recomendación depende del **umbral** (0.50 por defecto).
- No se usa `Thyroid_Cancer_Risk` como variable (puntaje precalculado con posible fuga de información).

#### Limitaciones
- Dataset con señales de ser sintético: el desempeño no es extrapolable a pacientes reales.
- El modelo se apoya casi solo en **etnia, país y antecedentes** (radiación, yodo, familiares);
  TSH, T3, T4 y el tamaño del nódulo prácticamente no influyen. Esto no es coherente con la
  práctica clínica y podría trasladar **sesgos por etnia y país**.
- Malignos sin ningún factor de riesgo reciben siempre prioridad estándar (no son detectables
  con estas variables).
""")
