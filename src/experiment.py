"""Experimentación sistemática (TF1): búsqueda de hiperparámetros con Optuna
y seguimiento de experimentos con MLflow.

- Cada configuración se evalúa con CV estratificada de 5 folds SOLO sobre train
  (el preprocesamiento va dentro del Pipeline: se ajusta en cada fold).
- Métrica optimizada: PR-AUC (average precision) de la clase Malignant,
  independiente del umbral y adecuada al desbalance (23 % positivos).
- Cada trial queda registrado en MLflow (parámetros + métricas de CV).
- El mejor modelo de cada familia se reentrena con todo train y se evalúa
  una sola vez en validación. El test NO se usa aquí.

Uso (desde la raíz del repositorio, con el .venv activo):
    python -m src.experiment                 # las 3 familias, trials por defecto
    python -m src.experiment --model hgb     # solo una familia
    python -m src.experiment --quick         # prueba rápida (submuestra, 3 trials)

Ver resultados:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import json
import time

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from . import config as C
from .data import clean, get_xy, load_raw, split
from .evaluate import evaluate
from .features import build_preprocessor

EXPERIMENT_NAME = "TF1_thyroid_optuna"
TRACKING_URI = f"sqlite:///{(C.ROOT / 'mlflow.db').as_posix()}"
N_FOLDS = 5


# ---------------------------------------------------------------------------
# Espacios de búsqueda: cada función devuelve el Pipeline de un trial
# ---------------------------------------------------------------------------
def space_lr(trial):
    model = LogisticRegression(
        C=trial.suggest_float("C", 1e-3, 10, log=True),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        max_iter=2000,
    )
    return Pipeline([("prep", build_preprocessor(scale_numeric=True)), ("model", model)])


def space_rf(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 300, step=50),
        max_depth=trial.suggest_int("max_depth", 4, 20),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 100, log=True),
        max_features=trial.suggest_categorical("max_features", ["sqrt", 0.5]),
        max_samples=trial.suggest_float("max_samples", 0.3, 1.0),
        class_weight=trial.suggest_categorical(
            "class_weight", [None, "balanced", "balanced_subsample"]),
        n_jobs=-1, random_state=C.RANDOM_STATE,
    )
    return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("model", model)])


def space_hgb(trial):
    model = HistGradientBoostingClassifier(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_iter=trial.suggest_int("max_iter", 100, 500, step=50),
        max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 15, 63),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 200, log=True),
        l2_regularization=trial.suggest_float("l2_regularization", 1e-4, 10, log=True),
        class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        random_state=C.RANDOM_STATE,
    )
    return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("model", model)])


FAMILIES = {
    # clave: (nombre legible, espacio de búsqueda, trials por defecto)
    "lr": ("Regresión Logística", space_lr, 15),
    "rf": ("Random Forest", space_rf, 15),
    "hgb": ("HistGradientBoosting", space_hgb, 40),
}


# ---------------------------------------------------------------------------
# Evaluación de un trial con CV estratificada (con pruning por fold)
# ---------------------------------------------------------------------------
def cv_objective(trial, space_fn, X, y):
    pipe = space_fn(trial)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    scores = {"pr_auc": [], "roc_auc": [], "recall": [], "f1": []}
    t0 = time.time()

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        model = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[va])[:, 1]
        pred = (proba >= 0.5).astype(int)
        y_va = y.iloc[va]
        scores["pr_auc"].append(average_precision_score(y_va, proba))
        scores["roc_auc"].append(roc_auc_score(y_va, proba))
        scores["recall"].append(recall_score(y_va, pred, zero_division=0))
        scores["f1"].append(f1_score(y_va, pred, zero_division=0))

        trial.report(float(np.mean(scores["pr_auc"])), step=fold)
        if trial.should_prune():
            _log_trial(trial, scores, time.time() - t0, pruned=True)
            raise optuna.TrialPruned()

    _log_trial(trial, scores, time.time() - t0, pruned=False)
    return float(np.mean(scores["pr_auc"]))


def _log_trial(trial, scores, seconds, pruned):
    """Registra el trial como run anidado de MLflow."""
    with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
        mlflow.log_params(trial.params)
        mlflow.set_tags({"trial": trial.number, "pruned": pruned,
                         "folds_completados": len(scores["pr_auc"])})
        for k, v in scores.items():
            mlflow.log_metric(f"cv_{k}_mean", float(np.mean(v)))
            mlflow.log_metric(f"cv_{k}_std", float(np.std(v)))
        mlflow.log_metric("segundos", seconds)


# ---------------------------------------------------------------------------
# Estudio por familia
# ---------------------------------------------------------------------------
def run_family(key, X_train, y_train, X_val, y_val, n_trials, quick):
    name, space_fn, _ = FAMILIES[key]
    print(f"\n=== {name}: {n_trials} trials ===")

    sampler = optuna.samplers.TPESampler(seed=C.RANDOM_STATE)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                study_name=f"{key}_{EXPERIMENT_NAME}")

    with mlflow.start_run(run_name=f"{key}_study") as parent:
        mlflow.set_tags({"familia": name, "quick": quick, "n_folds": N_FOLDS,
                         "metrica_objetivo": "cv_pr_auc_mean",
                         "n_train": len(X_train)})
        study.optimize(lambda t: cv_objective(t, space_fn, X_train, y_train),
                       n_trials=n_trials, show_progress_bar=False)

        best = study.best_trial
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
        print(f"Mejor trial #{best.number}: CV PR-AUC={best.value:.4f}  {best.params}")

        # Reentrena la mejor configuración con todo train y evalúa UNA vez en validación
        best_pipe = space_fn(optuna.trial.FixedTrial(best.params))
        best_pipe.fit(X_train, y_train)
        proba_val = best_pipe.predict_proba(X_val)[:, 1]
        val = evaluate(y_val, (proba_val >= 0.5).astype(int), proba_val)

        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.log_metric("best_cv_pr_auc", best.value)
        mlflow.log_metric("best_trial", best.number)
        mlflow.log_metric("n_trials_completos", len(completed))
        mlflow.log_metric("n_trials_podados", len(pruned))
        for k, v in val.items():
            mlflow.log_metric("val_" + k.lower().replace(" ", "_")
                              .replace("(", "").replace(")", "").replace("-", "_"), v)

        if not quick:
            C.MODELS_DIR.mkdir(exist_ok=True)
            path = C.MODELS_DIR / f"best_{key}.joblib"
            joblib.dump(best_pipe, path)
            mlflow.log_artifact(str(path))

        best_cv_std = next(
            (r for r in mlflow.search_runs(
                filter_string=f"tags.mlflow.parentRunId = '{parent.info.run_id}' "
                              f"and tags.trial = '{best.number}'").to_dict("records")),
            {}).get("metrics.cv_pr_auc_std", np.nan)

    return {
        "Modelo": name,
        "Trials (completos/podados)": f"{len(completed)}/{len(pruned)}",
        "Mejor trial": best.number,
        "CV PR-AUC (media)": round(best.value, 4),
        "CV PR-AUC (std)": round(float(best_cv_std), 4),
        **{f"Val {k}": round(v, 4) for k, v in val.items()},
        "Mejores hiperparámetros": json.dumps(best.params, ensure_ascii=False),
        "MLflow run_id": parent.info.run_id,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["all", *FAMILIES], default="all")
    parser.add_argument("--trials", type=int, default=None,
                        help="sobrescribe el número de trials por familia")
    parser.add_argument("--quick", action="store_true",
                        help="prueba rápida: submuestra de 20 000 filas de train y 3 trials")
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME + ("_quick" if args.quick else ""))

    df = clean(load_raw())
    X, y = get_xy(df)
    X_train, X_val, _X_test, y_train, y_val, _y_test = split(X, y)  # test reservado
    if args.quick:
        X_train = X_train.sample(20_000, random_state=C.RANDOM_STATE)
        y_train = y_train.loc[X_train.index]
    print(f"Train={len(X_train)}  Val={len(X_val)}  (test no se usa)")

    keys = list(FAMILIES) if args.model == "all" else [args.model]
    rows = []
    for key in keys:
        n_trials = args.trials or (3 if args.quick else FAMILIES[key][2])
        rows.append(run_family(key, X_train, y_train, X_val, y_val, n_trials, args.quick))

    summary = pd.DataFrame(rows)
    print("\n" + summary.drop(columns=["Mejores hiperparámetros", "MLflow run_id"])
          .to_string(index=False))
    if not args.quick:
        out = C.REPORTS_DIR / "experimentos_resumen.csv"
        if args.model != "all" and out.exists():  # actualiza solo la familia corrida
            prev = pd.read_csv(out)
            summary = pd.concat([prev[~prev["Modelo"].isin(summary["Modelo"])], summary])
        summary.to_csv(out, index=False)
        print(f"\nResumen guardado en {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
