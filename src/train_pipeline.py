"""
Pipeline d'entraînement reproductible du modèle de scoring.

Un seul point d'entrée produit TOUS les artefacts consommés par
l'application, ce qui garantit qu'ils sont cohérents entre eux :

    artifacts/model.joblib            pipeline sklearn (préprocessing + XGBoost)
    artifacts/model_metadata.json     version, empreintes, métriques, librairies
    artifacts/policy.json             seuils de décision optimisés
    artifacts/reference_profile.json  distributions de référence (monitoring PSI)

Usage :
    python src/train_pipeline.py [--data data/credit_risk_dataset.csv]

Choix de modélisation (documentés pour la validation du modèle / MRM) :
- XGBoost avec contraintes de monotonie sur les variables dont le sens
  économique est connu (un taux d'intérêt plus élevé ou un ratio prêt/revenu
  plus élevé ne peuvent pas *réduire* le risque) : le modèle reste
  explicable et défendable face au régulateur.
- Les valeurs aberrantes manifestes (âge > 100 ans, ancienneté > 60 ans)
  sont retirées ; les valeurs manquantes restent NaN et sont gérées
  nativement par XGBoost.
- Seuils de décision dérivés d'un appétit au risque explicite plutôt que
  fixés arbitrairement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"

TARGET = "loan_status"
NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]
CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Sens économique attendu (+1 : le risque augmente avec la variable,
# -1 : il diminue, 0 : libre). Appliqué aux variables numériques uniquement.
MONOTONE = {
    "person_income": -1,
    "loan_int_rate": 1,
    "loan_percent_income": 1,
}

# Appétit au risque utilisé pour calibrer les seuils de décision.
MAX_ACCEPTED_DEFAULT_RATE = 0.04   # taux de défaut max toléré dans la zone "Accept"
MIN_REJECTED_DEFAULT_RATE = 0.75   # précision min. exigée dans la zone "Reject"

RANDOM_STATE = 42


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip().str.upper()
    n0 = len(df)
    df = df[(df["person_age"] <= 100) & ~(df["person_emp_length"] > 60)]
    df = df.drop_duplicates()
    print(f"Données : {n0} lignes, {len(df)} après nettoyage (aberrations + doublons).")
    return df.reset_index(drop=True)


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )
    # Les colonnes numériques sortent en premier du ColumnTransformer, dans
    # l'ordre de NUMERIC_FEATURES : les contraintes de monotonie y sont
    # alignées dans main() (voir _monotone_vector).
    classifier = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.0,
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def _monotone_vector(pipeline: Pipeline, X: pd.DataFrame) -> tuple:
    pre = pipeline.named_steps["preprocessor"]
    n_out = pre.fit(X).transform(X.head(1)).shape[1]
    vec = [MONOTONE.get(f, 0) for f in NUMERIC_FEATURES]
    vec += [0] * (n_out - len(vec))
    return tuple(vec)


def ks_statistic(y_true, y_score) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def optimise_thresholds(y_true: np.ndarray, proba: np.ndarray) -> dict:
    grid = np.round(np.arange(0.01, 0.80, 0.005), 3)
    t_accept = 0.05
    for t in grid:
        mask = proba < t
        if mask.sum() and y_true[mask].mean() <= MAX_ACCEPTED_DEFAULT_RATE:
            t_accept = float(t)
    t_reject = 0.5
    for t in grid:
        if t <= t_accept:
            continue
        mask = proba >= t
        if mask.sum() and y_true[mask].mean() >= MIN_REJECTED_DEFAULT_RATE:
            t_reject = float(t)
            break

    acc, rej = proba < t_accept, proba >= t_reject
    rev = ~acc & ~rej
    n = len(proba)
    return {
        "t_accept": t_accept,
        "t_reject": t_reject,
        "accept_rate": round(acc.sum() / n, 4),
        "review_rate": round(rev.sum() / n, 4),
        "reject_rate": round(rej.sum() / n, 4),
        "accepted_default_rate": round(float(y_true[acc].mean()) if acc.any() else 0.0, 4),
        "review_default_rate": round(float(y_true[rev].mean()) if rev.any() else 0.0, 4),
        "rejected_default_rate": round(float(y_true[rej].mean()) if rej.any() else 0.0, 4),
    }


def reference_profile(X: pd.DataFrame, proba: np.ndarray) -> dict:
    """Distributions de référence (population d'entraînement) pour le calcul
    du Population Stability Index en production."""
    profile = {"numeric": {}, "categorical": {}, "score": {}}
    for col in NUMERIC_FEATURES:
        s = X[col].dropna()
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        inner = edges[1:-1].tolist()
        counts = np.histogram(s, bins=[-np.inf, *inner, np.inf])[0]
        profile["numeric"][col] = {
            "edges": [round(float(e), 6) for e in inner],
            "proportions": [round(float(c) / len(s), 6) for c in counts],
            "mean": round(float(s.mean()), 4),
        }
    for col in CATEGORICAL_FEATURES:
        vc = X[col].value_counts(normalize=True)
        profile["categorical"][col] = {k: round(float(v), 6) for k, v in vc.items()}
    edges = np.unique(np.quantile(proba, np.linspace(0, 1, 11)))[1:-1].tolist()
    counts = np.histogram(proba, bins=[-np.inf, *edges, np.inf])[0]
    profile["score"] = {
        "edges": [round(float(e), 6) for e in edges],
        "proportions": [round(float(c) / len(proba), 6) for c in counts],
        "mean_pd": round(float(proba.mean()), 6),
    }
    return profile


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(BASE_DIR / "data" / "credit_risk_dataset.csv"))
    args = parser.parse_args()
    data_path = Path(args.data)

    df = load_and_clean(data_path)
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.named_steps["classifier"].set_params(
        monotone_constraints=_monotone_vector(pipeline, X_train)
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    print(f"AUC validation croisée : {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

    pipeline.fit(X_train, y_train)
    proba_test = pipeline.predict_proba(X_test)[:, 1]
    y_test_np = y_test.to_numpy()

    auc = roc_auc_score(y_test_np, proba_test)
    metrics = {
        "cv_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_auc_std": round(float(cv_auc.std()), 4),
        "test_auc": round(float(auc), 4),
        "test_gini": round(float(2 * auc - 1), 4),
        "test_ks_statistic": round(ks_statistic(y_test_np, proba_test), 4),
        "test_brier_score": round(float(brier_score_loss(y_test_np, proba_test)), 4),
        "test_default_rate": round(float(y_test_np.mean()), 4),
    }
    print(json.dumps(metrics, indent=2))

    policy_stats = optimise_thresholds(y_test_np, proba_test)
    print("Politique :", json.dumps(policy_stats, indent=2))

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(pipeline, model_path)

    trained_at = datetime.now(timezone.utc)
    metadata = {
        "version": f"xgb-mono-{trained_at:%Y%m%d-%H%M%S}",
        "trained_at_utc": trained_at.isoformat(timespec="seconds"),
        "algorithm": "XGBoost (contraintes de monotonie) + OneHotEncoder",
        "features": FEATURES,
        "monotone_constraints": MONOTONE,
        "dataset_fingerprint_sha256": sha256_file(data_path)[:16],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        **metrics,
        "policy": policy_stats,
        "risk_appetite": {
            "max_accepted_default_rate": MAX_ACCEPTED_DEFAULT_RATE,
            "min_rejected_default_rate": MIN_REJECTED_DEFAULT_RATE,
        },
        "libraries": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "sha256": sha256_file(model_path),
    }

    (ARTIFACTS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "policy.json").write_text(
        json.dumps({"t_accept": policy_stats["t_accept"], "t_reject": policy_stats["t_reject"]}, indent=2),
        encoding="utf-8",
    )
    proba_train = pipeline.predict_proba(X_train)[:, 1]
    (ARTIFACTS_DIR / "reference_profile.json").write_text(
        json.dumps(reference_profile(X_train, proba_train), indent=2), encoding="utf-8"
    )
    print(f"Artefacts écrits dans {ARTIFACTS_DIR} (version {metadata['version']}).")


if __name__ == "__main__":
    main()
