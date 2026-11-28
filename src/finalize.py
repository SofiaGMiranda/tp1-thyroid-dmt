"""Selección del modelo final, elección del umbral y evaluación única en test (TF1).

1. Modelo: mejor CV PR-AUC de reports/experimentos_resumen.csv. Si otro modelo
   queda dentro de 1 desvío estándar del mejor, se prefiere el más simple
   (Regresión Logística < HistGradientBoosting < Random Forest).
2. Umbral: se analiza en VALIDACIÓN (nunca en test). El criterio inicial era el
   umbral más alto con recall >= 0.80, pero la curva recall/precisión tiene
   forma de escalón: el modelo produce dos niveles de probabilidad (~0.15 y
   ~0.70) y para llegar a recall 0.80 el umbral cae dentro del nivel bajo,
   donde casi no ordena (marca ~68 % de pacientes con precisión ~0.27, apenas
   sobre la tasa base de 0.23). Por eso se fija el umbral FINAL en 0.5, en el
   centro de la meseta (decisión estable), y el criterio de recall 0.80 queda
   documentado en la tabla como alternativa descartada.
3. Test: se evalúa UNA sola vez, con el modelo y el umbral ya fijados, junto a
   los baselines (Dummy estratificado y regla de dominio Risk = High).
4. Guarda models/final_model.joblib y models/final_meta.json (los usa la app).

Uso (desde la raíz del repositorio, con el .venv activo):
    python -m src.finalize
"""
import json
import shutil

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             fbeta_score, precision_recall_curve)

from . import config as C
from .data import clean, get_xy, load_raw, split
from .evaluate import evaluate

TARGET_RECALL = 0.80     # criterio analizado y descartado (ver docstring)
FINAL_THRESHOLD = 0.5    # umbral final: centro de la meseta de la curva
KEYS = {"Regresión Logística": "lr", "HistGradientBoosting": "hgb", "Random Forest": "rf"}
SIMPLICITY = {"lr": 0, "hgb": 1, "rf": 2}  # menor = más simple / interpretable


def choose_model(summary: pd.DataFrame):
    s = summary.copy()
    s["key"] = s["Modelo"].map(KEYS)
    best = s.loc[s["CV PR-AUC (media)"].idxmax()]
    tol = best["CV PR-AUC (std)"]
    cands = s[s["CV PR-AUC (media)"] >= best["CV PR-AUC (media)"] - tol]
    chosen = cands.sort_values("key", key=lambda k: k.map(SIMPLICITY)).iloc[0]
    reason = (f"Mejor CV PR-AUC: {best['Modelo']} ({best['CV PR-AUC (media)']:.4f} ± {tol:.4f}). "
              f"Modelos dentro de 1 desvío: {', '.join(cands['Modelo'])}. "
              f"Se elige el más simple: {chosen['Modelo']}.")
    return chosen, reason


def choose_threshold(y_val, proba_val):
    prec, rec, thr = precision_recall_curve(y_val, proba_val)
    prec, rec = prec[:-1], rec[:-1]          # alinear con thr
    ok = np.where(rec >= TARGET_RECALL)[0]
    i = ok[-1]                               # umbral más alto que cumple el recall
    return float(thr[i]), prec, rec, thr


def threshold_table(y_val, proba_val, thr_rec):
    grid = np.linspace(0.05, 0.95, 181)
    f1 = [f1_score(y_val, proba_val >= t, zero_division=0) for t in grid]
    f2 = [fbeta_score(y_val, proba_val >= t, beta=2, zero_division=0) for t in grid]
    options = {
        f"{FINAL_THRESHOLD} (elegido)": FINAL_THRESHOLD,
        f"Recall ≥ {TARGET_RECALL:.2f} (descartado)": thr_rec,
        "Máximo F1": float(grid[int(np.argmax(f1))]),
        "Máximo F2": float(grid[int(np.argmax(f2))]),
    }
    rows = []
    for name, t in options.items():
        pred = (proba_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
        r = evaluate(y_val, pred, proba_val)
        rows.append({"Criterio": name, "Umbral": round(t, 4),
                     "Recall": r["Recall (Malignant)"],
                     "Precisión": r["Precision (Malignant)"],
                     "F1": r["F1 (Malignant)"], "Especificidad": r["Specificity"],
                     "% marcados prioridad alta": pred.mean() * 100,
                     "VP": tp, "FP": fp, "FN": fn, "VN": tn,
                     "FP por cada VP": fp / tp if tp else np.nan})
    return pd.DataFrame(rows).round(3)


def plot_threshold(prec, rec, thr, chosen, thr_rec, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thr, rec, label="Recall (Malignant)")
    ax.plot(thr, prec, label="Precisión (Malignant)")
    ax.axvline(chosen, ls="--", c="k", lw=1, label=f"Umbral elegido = {chosen:.2f}")
    ax.axvline(thr_rec, ls=":", c="tab:red", lw=1,
               label=f"Recall ≥ {TARGET_RECALL:.2f} = {thr_rec:.3f} (descartado)")
    ax.axhline(TARGET_RECALL, ls=":", c="gray", lw=1)
    ax.set(xlabel="Umbral", ylabel="Valor", title="Recall y precisión vs. umbral (validación)",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_cm(y, pred, path, title):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_predictions(
        y, pred, display_labels=["Benign", "Malignant"], cmap="Blues",
        values_format=",", ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    summary = pd.read_csv(C.REPORTS_DIR / "experimentos_resumen.csv")
    chosen, reason = choose_model(summary)
    key = chosen["key"]
    print(reason)
    pipe = joblib.load(C.MODELS_DIR / f"best_{key}.joblib")

    df = clean(load_raw())
    X, y = get_xy(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split(X, y)

    # --- Umbral en validación -------------------------------------------------
    proba_val = pipe.predict_proba(X_val)[:, 1]
    thr_rec, prec, rec, thr_curve = choose_threshold(y_val, proba_val)
    thr = FINAL_THRESHOLD
    tabla_umbral = threshold_table(y_val, proba_val, thr_rec)
    print(f"\nUmbral final: {thr}  (umbral con recall ≥ {TARGET_RECALL}: {thr_rec:.4f}, descartado)")
    print(tabla_umbral.to_string(index=False))
    tabla_umbral.to_csv(C.REPORTS_DIR / "umbral_validacion.csv", index=False)
    plot_threshold(prec, rec, thr_curve, thr, thr_rec,
                   C.FIGURES_DIR / "14_umbral_validacion.png")
    val_metrics = evaluate(y_val, (proba_val >= thr).astype(int), proba_val)

    # --- Evaluación única en test ----------------------------------------------
    proba_test = pipe.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= thr).astype(int)

    dummy = DummyClassifier(strategy="stratified", random_state=C.RANDOM_STATE)
    dummy.fit(X_train, y_train)
    risk_test = df.loc[X_test.index, "Thyroid_Cancer_Risk"]
    risk_score = risk_test.map({"Low": 0, "Medium": 1, "High": 2})

    results = {
        "Baseline: Dummy estratificado": evaluate(
            y_test, dummy.predict(X_test), dummy.predict_proba(X_test)[:, 1]),
        "Baseline: regla Risk = High": evaluate(
            y_test, (risk_test == "High").astype(int), risk_score),
        f"{chosen['Modelo']} (umbral {thr_rec:.3f}, recall ≥ {TARGET_RECALL}, descartado)":
            evaluate(y_test, (proba_test >= thr_rec).astype(int), proba_test),
        f"{chosen['Modelo']} (umbral {thr}) — FINAL": evaluate(
            y_test, pred_test, proba_test),
    }
    agree = float(((proba_test >= thr) == (risk_test == "High").to_numpy()).mean())
    print(f"\nCoincidencia de la decisión del modelo con la regla Risk = High en test: "
          f"{agree:.2%}")
    tabla_test = pd.DataFrame(results).T.round(3)
    print("\nEvaluación en TEST (una sola vez):")
    print(tabla_test.to_string())
    tabla_test.to_csv(C.REPORTS_DIR / "metricas_test.csv")
    plot_cm(y_test, pred_test, C.FIGURES_DIR / "15_matriz_confusion_test.png",
            f"Test – {chosen['Modelo']} (umbral {thr})")

    # Predicciones de test para el análisis de errores (bloque 4)
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    pred_df = X_test.copy()
    pred_df["Thyroid_Cancer_Risk"] = risk_test
    pred_df["y_true"] = y_test.values
    pred_df["proba"] = proba_test
    pred_df["y_pred"] = pred_test
    pred_df.to_csv(C.DATA_PROCESSED / "predicciones_test.csv", index_label="row_id")

    # --- Artefactos para la app -------------------------------------------------
    shutil.copyfile(C.MODELS_DIR / f"best_{key}.joblib", C.MODELS_DIR / "final_model.joblib")
    final = results[f"{chosen['Modelo']} (umbral {thr}) — FINAL"]
    meta = {
        "modelo": chosen["Modelo"],
        "clave": key,
        "umbral": round(thr, 4),
        "criterio_umbral": (f"centro de la meseta de la curva recall/precisión en validación; "
                            f"el umbral con recall >= {TARGET_RECALL} ({thr_rec:.3f}) se descartó "
                            "porque marca ~68 % de pacientes con precisión ~0.27"),
        "coincidencia_con_regla_risk_high_test": round(agree, 4),
        "razon_seleccion": reason,
        "hiperparametros": json.loads(chosen["Mejores hiperparámetros"]),
        "mlflow_run_id": chosen["MLflow run_id"],
        "metricas_validacion": {k: round(float(v), 4) for k, v in val_metrics.items()},
        "metricas_test": {k: round(float(final[k]), 4) for k in
                          ["Recall (Malignant)", "Precision (Malignant)", "ROC-AUC", "PR-AUC"]},
    }
    (C.MODELS_DIR / "final_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nGuardado: models/final_model.joblib y models/final_meta.json")


if __name__ == "__main__":
    main()
