"""Exporta todas las configuraciones probadas (trials) desde MLflow a un CSV.

MLflow guarda los experimentos en mlflow.db (no se sube al repositorio). Este
script deja la trazabilidad completa en reports/experimentos_trials.csv: para
cada trial, su familia de modelo, hiperparámetros, si fue podado y sus métricas
de CV, de modo que se pueda identificar qué configuración produjo cada resultado.

Uso (desde la raíz del repositorio, con el .venv activo):
    python -m src.export_trials
"""
import mlflow
import pandas as pd

from . import config as C
from .experiment import EXPERIMENT_NAME, TRACKING_URI


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME])
    if runs.empty:
        raise SystemExit("No hay runs en MLflow: ejecutá primero `python -m src.experiment`.")

    parents = runs[runs["tags.trial"].isna()]
    family = dict(zip(parents["run_id"], parents["tags.familia"]))
    best = dict(zip(parents["run_id"], parents["metrics.best_trial"]))

    t = runs[runs["tags.trial"].notna()].copy()
    parent_id = t["tags.mlflow.parentRunId"]
    t["modelo"] = parent_id.map(family)
    t["trial"] = t["tags.trial"].astype(int)
    t["es_mejor"] = t["trial"] == parent_id.map(best)
    t["podado"] = t["tags.pruned"] == "True"
    t["folds_completados"] = t["tags.folds_completados"].astype(int)

    param_cols = sorted(c for c in t.columns if c.startswith("params."))
    metric_cols = [f"metrics.cv_{m}_{s}" for m in ["pr_auc", "roc_auc", "recall", "f1"]
                   for s in ["mean", "std"]] + ["metrics.segundos"]
    out = t[["modelo", "trial", "es_mejor", "podado", "folds_completados"]
            + metric_cols + param_cols + ["run_id"]].copy()
    out.columns = [c.replace("params.", "").replace("metrics.", "") for c in out.columns]
    out = out.sort_values(["modelo", "trial"]).round(5)

    path = C.REPORTS_DIR / "experimentos_trials.csv"
    out.to_csv(path, index=False)
    # Nota: en los trials podados cv_*_mean promedia solo los folds completados,
    # por eso no son comparables con los completos (ver folds_completados).
    summary = out.groupby("modelo").agg(trials=("trial", "size"), podados=("podado", "sum"))
    summary["mejor_cv_pr_auc (completos)"] = out[~out["podado"]].groupby("modelo")[
        "cv_pr_auc_mean"].max()
    print(summary.to_string())
    print(f"\nGuardado en {path.relative_to(C.ROOT)} ({len(out)} filas)")


if __name__ == "__main__":
    main()
