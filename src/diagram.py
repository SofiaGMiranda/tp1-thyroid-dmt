"""Genera la figura del diagrama de arquitectura de la solución (TF1).

Dos filas:
- Entrenamiento (offline): datos → limpieza/split → Pipeline → Optuna + MLflow →
  selección + umbral → artefactos.
- Uso (app): usuario → Streamlit → Pipeline → modelo → probabilidad/decisión + SHAP.

Uso (desde la raíz del repositorio):
    python -m src.diagram
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import config as C

TEAL, LIGHT, ORANGE, LORANGE = "#0F766E", "#E7F0EF", "#C2410C", "#FFF1E6"


def box(ax, x, y, text, w=1.9, h=0.95, fc=LIGHT, ec=TEAL):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.6, color="#1F2937")


def arrow(ax, x1, y1, x2, y2, color=TEAL, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 color=color, lw=1.4, linestyle=ls))


def main():
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # --- Fila 1: entrenamiento (offline) ---------------------------------------
    y1 = 3.75
    ax.text(0.15, 4.85, "Entrenamiento (offline, scripts en src/)", fontsize=10.5,
            fontweight="bold", color=TEAL)
    top = [
        (1.2, "Datos Kaggle\n212 691 × 17\n(data/raw)"),
        (3.45, "Limpieza + split\nestratificado\n70 / 15 / 15"),
        (5.7, "Pipeline sklearn\nimputación + escalado\n+ One-Hot"),
        (7.95, "Optuna + MLflow\nCV 5 folds (train)\nLR · RF · HGB"),
        (10.2, "Selección + umbral\n(validación)\nHGB · umbral 0.5"),
        (12.55, "Evaluación única\nen test\n+ artefactos"),
    ]
    for x, t in top:
        box(ax, x, y1, t)
    for (xa, _), (xb, _) in zip(top, top[1:]):
        arrow(ax, xa + 0.95, y1, xb - 0.95, y1)

    # KMeans/PCA y SHAP como análisis laterales
    box(ax, 5.7, 2.35, "KMeans + PCA\n(segmentos)", w=1.7, h=0.7, fc=LORANGE, ec=ORANGE)
    box(ax, 12.55, 2.35, "SHAP + análisis\nde errores", w=1.7, h=0.7, fc=LORANGE, ec=ORANGE)
    arrow(ax, 5.7, y1 - 0.48, 5.7, 2.7, color=ORANGE, ls="--")
    arrow(ax, 12.55, y1 - 0.48, 12.55, 2.7, color=ORANGE, ls="--")

    # --- Fila 2: uso (app) --------------------------------------------------------
    y2 = 0.85
    ax.text(0.15, 1.75, "Uso (app/app.py)", fontsize=10.5, fontweight="bold", color=TEAL)
    bottom = [
        (1.2, "Usuario\n(formulario o CSV)"),
        (3.45, "App Streamlit"),
        (5.7, "Mismo Pipeline\n(final_model.joblib)"),
        (7.95, "HistGradient-\nBoosting"),
        (10.2, "Probabilidad\n+ umbral → prioridad"),
    ]
    for x, t in bottom:
        box(ax, x, y2, t, h=0.85)
    for (xa, _), (xb, _) in zip(bottom, bottom[1:]):
        arrow(ax, xa + 0.95, y2, xb - 0.95, y2)
    box(ax, 12.55, y2, "Explicación SHAP\npor paciente", h=0.85, fc=LORANGE, ec=ORANGE)
    arrow(ax, 11.15, y2, 11.6, y2, color=ORANGE)

    # artefactos → app
    ax.annotate("", xy=(6.35, y2 + 0.43), xytext=(12.0, y1 - 0.48),
                arrowprops=dict(arrowstyle="-|>", color="#6B7280", lw=1.2, ls=":",
                                connectionstyle="arc3,rad=0.12"))
    ax.text(9.3, 2.05, "final_model.joblib + final_meta.json", fontsize=8, color="#6B7280",
            ha="center", style="italic")

    fig.tight_layout()
    path = C.FIGURES_DIR / "24_arquitectura.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Guardado en {path.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
