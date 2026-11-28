"""Segmentación de pacientes (TF1, técnica de la 2ª mitad): KMeans + PCA.

Pregunta: ¿existen grupos de pacientes con perfiles distintos y, en ellos,
el modelo se comporta de forma desigual?

- Las variables se preprocesan con el MISMO ColumnTransformer del modelo
  (numéricas estandarizadas + One-Hot) y SIN la variable objetivo.
- Preprocesador, KMeans y PCA se ajustan SOLO con train; validación solo se
  transforma (sin leakage). El test no se usa.
- k se elige comparando inercia (codo) y silhouette para k = 2..8.
- PCA se usa solo para visualizar en 2D (no alimenta al modelo).

Uso (desde la raíz del repositorio, con el .venv activo):
    python -m src.segments            # elige k automáticamente (mejor silhouette)
    python -m src.segments --k 4      # fija k
"""
import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from . import config as C
from .data import clean, get_xy, load_raw, split
from .evaluate import evaluate
from .features import build_preprocessor

K_RANGE = range(2, 9)
SIL_SAMPLE = 10_000     # silhouette es O(n²): se calcula sobre una muestra
PLOT_SAMPLE = 6_000     # puntos dibujados en el scatter de PCA


def select_k(Z):
    """Inercia y silhouette para cada k (ajustado sobre train preprocesado)."""
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(Z)
        sil = silhouette_score(Z, km.labels_, sample_size=SIL_SAMPLE,
                               random_state=C.RANDOM_STATE)
        rows.append({"k": k, "inercia": km.inertia_, "silhouette": sil})
        print(f"k={k}  inercia={km.inertia_:,.0f}  silhouette={sil:.3f}")
    return pd.DataFrame(rows)


def profile(X, y, labels):
    """Perfil de cada segmento: tamaño, tasa de malignidad y rasgos dominantes."""
    df = X.copy()
    df["cluster"] = labels
    df["maligno"] = y.values
    rows = []
    for k, g in df.groupby("cluster"):
        r = {"cluster": k, "n": len(g), "% pacientes": len(g) / len(df) * 100,
             "tasa malignidad %": g["maligno"].mean() * 100}
        for c in C.NUMERIC_COLS:
            r[f"{c} (media)"] = g[c].mean()
        for c in C.BINARY_COLS:
            top = g[c].value_counts(normalize=True)
            r[f"{c} (moda)"] = f"{top.index[0]} {top.iloc[0]*100:.0f}%"
        for c in C.NOMINAL_COLS:
            top = g[c].value_counts(normalize=True)
            r[f"{c} (moda)"] = f"{top.index[0]} {top.iloc[0]*100:.0f}%"
        rows.append(r)
    return pd.DataFrame(rows).round(2)


def plot_k(sel, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(sel["k"], sel["inercia"], "o-")
    ax[0].set(title="Método del codo", xlabel="k", ylabel="Inercia")
    ax[1].plot(sel["k"], sel["silhouette"], "o-", color="tab:orange")
    ax[1].set(title="Silhouette (muestra de train)", xlabel="k", ylabel="Silhouette")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pca(P, y, labels, pca, path):
    rng = np.random.default_rng(C.RANDOM_STATE)
    idx = rng.choice(len(P), size=min(PLOT_SAMPLE, len(P)), replace=False)
    ev = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    sns.scatterplot(x=P[idx, 0], y=P[idx, 1],
                    hue=np.where(y.values[idx] == 1, "Malignant", "Benign"),
                    hue_order=["Benign", "Malignant"], s=8, alpha=0.5, ax=ax[0],
                    linewidth=0)
    ax[0].set(title="PCA coloreado por diagnóstico")
    sns.scatterplot(x=P[idx, 0], y=P[idx, 1], hue=labels[idx].astype(str), s=8,
                    alpha=0.5, ax=ax[1], palette="tab10", linewidth=0)
    ax[1].set(title="PCA coloreado por segmento (KMeans)")
    for a in ax:
        a.set(xlabel=f"PC1 ({ev[0]:.1f} % var.)", ylabel=f"PC2 ({ev[1]:.1f} % var.)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_variance(Z, path):
    pca_full = PCA(random_state=C.RANDOM_STATE).fit(Z)
    cum = np.cumsum(pca_full.explained_variance_ratio_) * 100
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(range(1, len(cum) + 1), pca_full.explained_variance_ratio_ * 100,
           label="por componente")
    ax.plot(range(1, len(cum) + 1), cum, "o-", color="tab:red", label="acumulada")
    ax.axhline(80, ls="--", c="gray", lw=1)
    ax.set(title="Varianza explicada por PCA (train)", xlabel="Componente",
           ylabel="% varianza")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return int(np.searchsorted(cum, 80) + 1)


def performance_by_segment(X_val, y_val, labels_val):
    """Desempeño del mejor modelo del bloque 1 por segmento (si ya existe)."""
    path = C.MODELS_DIR / "best_hgb.joblib"
    if not path.exists():
        print(f"\n[aviso] No existe {path.name}: el desempeño por segmento se "
              "calculará cuando termine la experimentación (bloque 1).")
        return None
    model = joblib.load(path)
    proba = model.predict_proba(X_val)[:, 1]
    rows = []
    for k in np.unique(labels_val):
        m = labels_val == k
        r = evaluate(y_val[m], (proba[m] >= 0.5).astype(int), proba[m])
        rows.append({"cluster": k, "n val": int(m.sum()),
                     "tasa malignidad %": y_val[m].mean() * 100, **r})
    return pd.DataFrame(rows).round(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=None, help="número de segmentos")
    args = parser.parse_args()

    df = clean(load_raw())
    X, y = get_xy(df)
    X_train, X_val, _X_test, y_train, y_val, _y_test = split(X, y)  # test reservado

    prep = build_preprocessor(scale_numeric=True).fit(X_train)
    Z_train, Z_val = prep.transform(X_train), prep.transform(X_val)
    print(f"Train={Z_train.shape}  Val={Z_val.shape}  (test no se usa)\n")

    sel = select_k(Z_train)
    k = args.k or int(sel.loc[sel["silhouette"].idxmax(), "k"])
    print(f"\nk elegido = {k}")

    segmenter = Pipeline([
        ("prep", prep),
        ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE)),
    ])
    segmenter.named_steps["kmeans"].fit(Z_train)
    lab_train = segmenter.named_steps["kmeans"].labels_
    lab_val = segmenter.predict(X_val)

    pca = PCA(n_components=2, random_state=C.RANDOM_STATE).fit(Z_train)

    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_k(sel, C.FIGURES_DIR / "11_seleccion_k.png")
    plot_pca(pca.transform(Z_train), y_train, lab_train, pca,
             C.FIGURES_DIR / "12_pca_diagnostico_segmentos.png")
    n80 = plot_variance(Z_train, C.FIGURES_DIR / "13_varianza_pca.png")
    print(f"Componentes necesarias para 80 % de varianza: {n80} de {Z_train.shape[1]}")

    perfil = profile(X_train, y_train, lab_train)
    print("\nPerfil de segmentos (train):")
    print(perfil.to_string(index=False))

    sel.round(4).to_csv(C.REPORTS_DIR / "segmentos_seleccion_k.csv", index=False)
    perfil.to_csv(C.REPORTS_DIR / "segmentos_perfil.csv", index=False)
    C.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(segmenter, C.MODELS_DIR / "segmenter.joblib")

    perf = performance_by_segment(X_val, y_val, lab_val)
    if perf is not None:
        print("\nDesempeño del mejor HGB por segmento (validación, umbral 0.5):")
        print(perf.to_string(index=False))
        perf.to_csv(C.REPORTS_DIR / "segmentos_desempeno_val.csv", index=False)


if __name__ == "__main__":
    main()
