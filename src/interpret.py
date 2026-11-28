"""Interpretabilidad del modelo final (TF1): SHAP global y local + contraste
con permutation importance.

- SHAP se calcula sobre una muestra de TEST con el modelo final ya fijado
  (no se reentrena nada). Para HGB/RF se usa TreeExplainer (exacto para
  árboles); para Regresión Logística, LinearExplainer.
- Los valores SHAP están en la escala de salida del modelo (log-odds para HGB/LR).
- Las columnas One-Hot de Country / Ethnicity se agregan por variable original
  para la importancia global (suma de |SHAP| de sus categorías).
- Permutation importance (sobre las variables ORIGINALES, en validación, con
  PR-AUC) sirve como control: si ambos métodos coinciden, la lectura es más robusta.
- Casos locales: el verdadero positivo más seguro, el falso negativo más
  "escondido" y el falso positivo más seguro (enlaza con el análisis de errores).

Uso (desde la raíz del repositorio, con el .venv activo; requiere src.finalize):
    python -m src.interpret
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from . import config as C
from .data import clean, get_xy, load_raw, split

N_SHAP = 3_000      # filas de test explicadas
N_PERM = 10_000     # filas de validación para permutation importance
N_BACKGROUND = 500  # fondo para LinearExplainer


def original_variable(feature_name):
    """'Country_India' -> 'Country'; las demás ya coinciden con la variable original."""
    for col in C.NOMINAL_COLS + C.BINARY_COLS:
        if feature_name == col or feature_name.startswith(col + "_"):
            return col
    return feature_name


def shap_values_for(pipe, key, X_explain, X_background):
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = list(prep.get_feature_names_out())
    Z = pd.DataFrame(prep.transform(X_explain), columns=names, index=X_explain.index)
    if key == "lr":
        Zb = pd.DataFrame(prep.transform(X_background), columns=names)
        explainer = shap.LinearExplainer(model, Zb)
    else:
        explainer = shap.TreeExplainer(model)
    exp = explainer(Z)
    if exp.values.ndim == 3:                       # RF: (n, f, clases) -> clase 1
        exp = exp[:, :, 1]
    return exp, Z


def plot_global(imp, path):
    imp = imp.sort_values("SHAP medio |valor|")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp["variable"], imp["SHAP medio |valor|"])
    ax.set(title="Importancia global (SHAP, test)", xlabel="media |SHAP| (log-odds)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_beeswarm(exp, path):
    plt.figure()
    shap.plots.beeswarm(exp, max_display=15, show=False)
    plt.title("Distribución de efectos SHAP (test)")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close("all")


def plot_dependence(exp, Z, top, path):
    fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 3.6), sharey=True)
    for ax, f in zip(np.atleast_1d(axes), top):
        j = list(Z.columns).index(f)
        ax.scatter(Z[f], exp.values[:, j], s=4, alpha=0.3)
        ax.axhline(0, c="gray", lw=0.8)
        ax.set(title=f, xlabel="valor (preprocesado)")
    np.atleast_1d(axes)[0].set_ylabel("SHAP (log-odds)")
    fig.suptitle("Efecto de cada variable sobre la predicción (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pick_cases(y, proba, thr):
    y, proba = np.asarray(y), np.asarray(proba)
    pred = proba >= thr
    idx = np.arange(len(y))
    cases = {}
    tp = idx[(y == 1) & pred]
    fn = idx[(y == 1) & ~pred]
    fp = idx[(y == 0) & pred]
    if len(tp):
        cases["Verdadero positivo (más seguro)"] = tp[np.argmax(proba[tp])]
    if len(fn):
        cases["Falso negativo (prob. más baja)"] = fn[np.argmin(proba[fn])]
    if len(fp):
        cases["Falso positivo (prob. más alta)"] = fp[np.argmax(proba[fp])]
    return cases


def plot_local(exp, cases, proba, path_prefix):
    """Un waterfall por caso, cada uno en su propia figura (shap.plots.waterfall
    no respeta subplots y superpone las etiquetas)."""
    for i, (name, j) in enumerate(cases.items(), 1):
        shap.plots.waterfall(exp[j], max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(8, 4.5)
        plt.title(f"{name} — prob. estimada {proba[j]:.1%}", fontsize=11)
        plt.savefig(f"{path_prefix}_{i}.png", dpi=120, bbox_inches="tight")
        plt.close("all")


def main():
    pipe = joblib.load(C.MODELS_DIR / "final_model.joblib")
    meta = json.loads((C.MODELS_DIR / "final_meta.json").read_text(encoding="utf-8"))
    key, thr = meta["clave"], meta["umbral"]
    print(f"Modelo final: {meta['modelo']}  (umbral {thr})")

    df = clean(load_raw())
    X, y = get_xy(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split(X, y)

    X_exp = X_test.sample(N_SHAP, random_state=C.RANDOM_STATE)
    y_exp = y_test.loc[X_exp.index]
    X_bg = X_train.sample(N_BACKGROUND, random_state=C.RANDOM_STATE)
    exp, Z = shap_values_for(pipe, key, X_exp, X_bg)
    proba = pipe.predict_proba(X_exp)[:, 1]

    # --- Global: SHAP agregado por variable original + permutation importance ----
    abs_mean = pd.Series(np.abs(exp.values).mean(axis=0), index=Z.columns)
    shap_imp = abs_mean.groupby(abs_mean.index.map(original_variable)).sum()

    Xp = X_val.sample(N_PERM, random_state=C.RANDOM_STATE)
    perm = permutation_importance(pipe, Xp, y_val.loc[Xp.index], scoring="average_precision",
                                  n_repeats=5, random_state=C.RANDOM_STATE, n_jobs=-1)
    perm_imp = pd.Series(perm.importances_mean, index=Xp.columns)
    perm_std = pd.Series(perm.importances_std, index=Xp.columns)

    imp = pd.DataFrame({"SHAP medio |valor|": shap_imp,
                        "Permutation (caída PR-AUC)": perm_imp,
                        "Permutation std": perm_std}).fillna(0)
    imp["rank SHAP"] = imp["SHAP medio |valor|"].rank(ascending=False).astype(int)
    imp["rank Permutation"] = imp["Permutation (caída PR-AUC)"].rank(ascending=False).astype(int)
    imp = imp.sort_values("SHAP medio |valor|", ascending=False).reset_index(names="variable")
    print("\nImportancia global:")
    print(imp.round(4).to_string(index=False))
    rho = imp[["rank SHAP", "rank Permutation"]].corr(method="spearman").iloc[0, 1]
    print(f"\nCorrelación de Spearman entre rankings SHAP y Permutation: {rho:.2f}")
    imp.round(5).to_csv(C.REPORTS_DIR / "importancia_variables.csv", index=False)

    # Dirección del efecto: SHAP medio cuando la variable binaria vale "Yes"/positivo
    direction = []
    for f in Z.columns:
        x = Z[f].to_numpy()
        if set(np.unique(x)) <= {0.0, 1.0}:
            j = list(Z.columns).index(f)
            direction.append({"feature": f,
                              "SHAP medio si =1": exp.values[x == 1, j].mean(),
                              "SHAP medio si =0": exp.values[x == 0, j].mean(),
                              "% filas =1": x.mean() * 100})
    pd.DataFrame(direction).round(4).to_csv(C.REPORTS_DIR / "shap_direccion_binarias.csv",
                                            index=False)

    # --- Figuras -------------------------------------------------------------------
    plot_global(imp, C.FIGURES_DIR / "16_shap_importancia_global.png")
    plot_beeswarm(exp, C.FIGURES_DIR / "17_shap_beeswarm.png")
    top_num = [f for f in abs_mean.sort_values(ascending=False).index
               if f in C.NUMERIC_COLS][:4]
    plot_dependence(exp, Z, top_num, C.FIGURES_DIR / "18_shap_dependencia_numericas.png")
    cases = pick_cases(y_exp, proba, thr)
    plot_local(exp, cases, proba, C.FIGURES_DIR / "19_shap_caso_local")
    print("\nFiguras 16–19 guardadas en reports/figures/")


if __name__ == "__main__":
    main()
