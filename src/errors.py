"""Análisis de errores del modelo final sobre TEST (TF1).

Preguntas:
1. ¿Cómo se distribuyen las probabilidades de cada clase respecto del umbral?
2. ¿Hay segmentos (edad, país, etnia, antecedentes, tamaño del nódulo, puntaje
   de riesgo, segmento KMeans) donde el modelo detecta peor a los malignos o
   genera más falsos positivos?  -> recall / tasa de FP por segmento con
   intervalo de confianza de Wilson al 95 %: un segmento solo se marca como
   "distinto" si su intervalo NO contiene el valor global (evidencia), en lugar
   de interpretar cualquier diferencia (especulación).
3. ¿En qué se diferencian los malignos no detectados (FN) de los detectados
   (VP)? ¿Y los falsos positivos (FP) de los verdaderos negativos (VN)?

Usa data/processed/predicciones_test.csv (generado por src.finalize).

Uso (desde la raíz del repositorio, con el .venv activo):
    python -m src.errors
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

Z95 = 1.96
RISK_FACTORS = ["Family_History", "Radiation_Exposure", "Iodine_Deficiency",
                "Smoking", "Obesity", "Diabetes"]


def wilson(k, n):
    """Intervalo de confianza de Wilson (95 %) para una proporción k/n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + Z95**2 / n
    centre = (p + Z95**2 / (2 * n)) / den
    half = Z95 * np.sqrt(p * (1 - p) / n + Z95**2 / (4 * n**2)) / den
    return centre - half, centre + half


def add_segments(df):
    df = df.copy()
    df["Edad (grupo)"] = pd.cut(df["Age"], [0, 30, 45, 60, 75, 120],
                                labels=["<30", "30–44", "45–59", "60–74", "75+"], right=False)
    df["Nódulo (cm)"] = pd.cut(df["Nodule_Size"], [0, 1, 2, 3, 4, 10],
                               labels=["<1", "1–2", "2–3", "3–4", "4+"], right=False)
    df["N.º factores de riesgo"] = (df[RISK_FACTORS] == "Yes").sum(axis=1).clip(upper=4)
    df["N.º factores de riesgo"] = df["N.º factores de riesgo"].map(
        lambda v: "4+" if v == 4 else str(v))
    seg_path = C.MODELS_DIR / "segmenter.joblib"
    if seg_path.exists():
        df["Segmento KMeans"] = joblib.load(seg_path).predict(df[C.FEATURES]).astype(str)
    return df


SEGMENT_VARS = ["Edad (grupo)", "Gender", "Country", "Ethnicity", "Family_History",
                "Radiation_Exposure", "Iodine_Deficiency", "Nódulo (cm)",
                "N.º factores de riesgo", "Thyroid_Cancer_Risk", "Segmento KMeans"]


def segment_table(df):
    y, p = df["y_true"], df["y_pred"]
    glob_rec = (p[y == 1] == 1).mean()
    glob_fpr = (p[y == 0] == 1).mean()
    rows = []
    for var in [v for v in SEGMENT_VARS if v in df.columns]:
        for val, g in df.groupby(var, observed=True):
            pos, neg = g[g["y_true"] == 1], g[g["y_true"] == 0]
            tp, fp = int(pos["y_pred"].sum()), int(neg["y_pred"].sum())
            rec_lo, rec_hi = wilson(tp, len(pos))
            fpr_lo, fpr_hi = wilson(fp, len(neg))
            rec = tp / len(pos) if len(pos) else np.nan
            fpr = fp / len(neg) if len(neg) else np.nan
            rows.append({
                "variable": var, "segmento": str(val), "n": len(g),
                "% malignos": g["y_true"].mean() * 100,
                "recall": rec, "recall IC95 inf": rec_lo, "recall IC95 sup": rec_hi,
                "recall distinto?": ("menor" if rec_hi < glob_rec else
                                     "mayor" if rec_lo > glob_rec else ""),
                "tasa FP": fpr, "tasa FP IC95 inf": fpr_lo, "tasa FP IC95 sup": fpr_hi,
                "tasa FP distinta?": ("menor" if fpr_hi < glob_fpr else
                                      "mayor" if fpr_lo > glob_fpr else ""),
                "precisión": tp / (tp + fp) if (tp + fp) else np.nan,
            })
    return pd.DataFrame(rows), glob_rec, glob_fpr


def compare_groups(a, b, name_a, name_b):
    """Diferencias de perfil entre dos grupos de pacientes.
    Numéricas: diferencia de medias estandarizada (SMD, |SMD| > 0.1 se suele
    considerar relevante). Categóricas: diferencia en puntos porcentuales."""
    rows = []
    for c in C.NUMERIC_COLS:
        sd = np.sqrt((a[c].var() + b[c].var()) / 2)
        rows.append({"variable": c, "tipo": "numérica",
                     name_a: round(a[c].mean(), 3), name_b: round(b[c].mean(), 3),
                     "diferencia": (a[c].mean() - b[c].mean()) / sd if sd else 0.0,
                     "unidad": "SMD"})
    for c in C.CATEGORICAL_COLS + ["Thyroid_Cancer_Risk"]:
        for lvl in sorted(set(a[c]) | set(b[c])):
            pa, pb = (a[c] == lvl).mean() * 100, (b[c] == lvl).mean() * 100
            if c in C.BINARY_COLS and lvl in ("No", "Male"):
                continue  # el complemento no aporta información adicional
            rows.append({"variable": f"{c} = {lvl}", "tipo": "categórica",
                         name_a: round(pa, 1), name_b: round(pb, 1),
                         "diferencia": pa - pb, "unidad": "p.p."})
    out = pd.DataFrame(rows)
    out["|dif|"] = out["diferencia"].abs()
    return out.sort_values(["unidad", "|dif|"], ascending=[False, False]).drop(columns="|dif|")


def plot_proba(df, thr, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 51)
    ax.hist(df.loc[df.y_true == 0, "proba"], bins=bins, alpha=0.6, density=True, label="Benign")
    ax.hist(df.loc[df.y_true == 1, "proba"], bins=bins, alpha=0.6, density=True, label="Malignant")
    ax.axvline(thr, ls="--", c="k", lw=1, label=f"Umbral = {thr:.3f}")
    ax.set(title="Distribución de probabilidades por clase (test)",
           xlabel="Probabilidad estimada de malignidad", ylabel="Densidad")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_segments(seg, glob_rec, path):
    vars_ = [v for v in ["Edad (grupo)", "Country", "Ethnicity", "Family_History",
                         "Radiation_Exposure", "Iodine_Deficiency",
                         "N.º factores de riesgo", "Thyroid_Cancer_Risk"]
             if v in seg["variable"].unique()]
    s = seg[seg["variable"].isin(vars_)].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(s) + 1.2))
    ypos = np.arange(len(s))[::-1]
    colors = np.where(s["recall distinto?"] == "menor", "tab:red",
                      np.where(s["recall distinto?"] == "mayor", "tab:green", "tab:blue"))
    ax.errorbar(s["recall"], ypos,
                xerr=[s["recall"] - s["recall IC95 inf"], s["recall IC95 sup"] - s["recall"]],
                fmt="none", ecolor="gray", lw=1)
    ax.scatter(s["recall"], ypos, c=colors, s=18, zorder=3)
    ax.axvline(glob_rec, ls="--", c="k", lw=1, label=f"Recall global = {glob_rec:.2f}")
    ax.set_yticks(ypos, [f"{v}: {g}" for v, g in zip(s["variable"], s["segmento"])], fontsize=7)
    ax.set(xlabel="Recall (Malignant) con IC 95 % (Wilson)",
           title="Recall por segmento (test) — rojo: menor que el global; verde: mayor")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_profile(cmp, name_a, name_b, path, title, top=12):
    cat = cmp[cmp["unidad"] == "p.p."].head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(cat) + 1.2))
    ax.barh(cat["variable"], cat["diferencia"],
            color=np.where(cat["diferencia"] > 0, "tab:red", "tab:blue"))
    ax.axvline(0, c="k", lw=0.8)
    ax.set(xlabel=f"% en {name_a} − % en {name_b} (puntos porcentuales)", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    meta = json.loads((C.MODELS_DIR / "final_meta.json").read_text(encoding="utf-8"))
    thr = meta["umbral"]
    df = pd.read_csv(C.DATA_PROCESSED / "predicciones_test.csv")
    df = add_segments(df)
    y, p = df["y_true"], df["y_pred"]
    df["resultado"] = np.select([(y == 1) & (p == 1), (y == 1) & (p == 0),
                                 (y == 0) & (p == 1)], ["VP", "FN", "FP"], "VN")
    print(f"Modelo final: {meta['modelo']}  umbral={thr}  n test={len(df)}")
    print(df["resultado"].value_counts().to_string())

    # 1. Probabilidades
    plot_proba(df, thr, C.FIGURES_DIR / "20_probabilidades_por_clase.png")
    q = df.groupby("y_true")["proba"].describe()[["mean", "25%", "50%", "75%"]]
    print("\nProbabilidad estimada por clase real:\n", q.round(3).to_string())

    # 2. Segmentos
    seg, glob_rec, glob_fpr = segment_table(df)
    seg.round(4).to_csv(C.REPORTS_DIR / "errores_por_segmento.csv", index=False)
    plot_segments(seg, glob_rec, C.FIGURES_DIR / "21_recall_por_segmento.png")
    print(f"\nRecall global={glob_rec:.3f}  Tasa FP global={glob_fpr:.3f}")
    flagged = seg[(seg["recall distinto?"] != "") | (seg["tasa FP distinta?"] != "")]
    print("\nSegmentos con diferencias respaldadas por el IC 95 %:")
    print(flagged[["variable", "segmento", "n", "% malignos", "recall", "recall distinto?",
                   "tasa FP", "tasa FP distinta?"]].round(3).to_string(index=False)
          if len(flagged) else "  (ninguno)")

    # 3. Perfiles FN vs VP y FP vs VN
    fn_vp = compare_groups(df[df.resultado == "FN"], df[df.resultado == "VP"], "FN", "VP")
    fp_vn = compare_groups(df[df.resultado == "FP"], df[df.resultado == "VN"], "FP", "VN")
    fn_vp.round(3).to_csv(C.REPORTS_DIR / "errores_perfil_FN_vs_VP.csv", index=False)
    fp_vn.round(3).to_csv(C.REPORTS_DIR / "errores_perfil_FP_vs_VN.csv", index=False)
    plot_profile(fn_vp, "FN", "VP", C.FIGURES_DIR / "22_perfil_FN_vs_VP.png",
                 "Malignos no detectados (FN) vs. detectados (VP)")
    plot_profile(fp_vn, "FP", "VN", C.FIGURES_DIR / "23_perfil_FP_vs_VN.png",
                 "Falsos positivos (FP) vs. verdaderos negativos (VN)")
    print("\nFN vs VP (mayores diferencias):\n", fn_vp.head(10).round(3).to_string(index=False))
    print("\nFP vs VN (mayores diferencias):\n", fp_vn.head(10).round(3).to_string(index=False))

    # Malignos sin ningún factor de riesgo: ¿son los que el modelo no ve?
    mal = df[df.y_true == 1]
    sin = mal[(mal[RISK_FACTORS] == "No").all(axis=1)]
    print(f"\nMalignos sin ningún factor de riesgo: {len(sin)} "
          f"({len(sin)/len(mal):.1%} de los malignos); recall en ellos = "
          f"{sin['y_pred'].mean():.3f} vs global {glob_rec:.3f}")
    print("\nFiguras 20–23 y CSV de errores guardados en reports/")


if __name__ == "__main__":
    main()
