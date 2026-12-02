"""
Moteur de scoring crédit.

Responsabilités :
- charger l'artefact modèle versionné (jamais téléchargé "à la volée" depuis
  une URL non contrôlée : il est livré avec l'image, voir DEPLOYMENT.md) ;
- construire les variables du modèle avec exactement la même sémantique
  qu'à l'entraînement (src/train_pipeline.py) ;
- produire une évaluation complète du dossier : probabilité de défaut (PD),
  note interne, indicateurs financiers, règles de politique de crédit,
  recommandation finale, perte attendue et explicabilité SHAP.

Ce module ne touche pas à la base de données : il est appelé par la couche
workflow (scoring/workflow.py) qui persiste et journalise.
"""
from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

import pandas as pd
from django.conf import settings

from . import finance
from .rules import combine, evaluate_rules, get_policy

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

try:
    import numpy as np
    import shap
except ImportError:  # pragma: no cover
    shap = None
    np = None

logger = logging.getLogger("scoring")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(getattr(settings, "MODEL_PATH", BASE_DIR / "artifacts" / "model.joblib"))
POLICY_PATH = Path(getattr(settings, "POLICY_PATH", BASE_DIR / "artifacts" / "policy.json"))
METADATA_PATH = MODEL_PATH.parent / "model_metadata.json"
REFERENCE_PROFILE_PATH = MODEL_PATH.parent / "reference_profile.json"

DISPLAY_NAMES = {
    "loan_amnt": "Montant du prêt",
    "person_income": "Revenu annuel",
    "loan_int_rate": "Taux d'intérêt",
    "loan_percent_income": "Ratio prêt / revenu",
    "person_age": "Âge",
    "person_emp_length": "Ancienneté emploi",
    "cb_person_cred_hist_length": "Ancienneté historique de crédit",
    "loan_grade": "Cotation crédit",
    "person_home_ownership": "Logement",
    "loan_intent": "Objet du prêt",
    "cb_person_default_on_file": "Défaut antérieur",
}

# Échelle de notation interne : borne supérieure de PD de chaque classe.
# 1 = meilleur risque, 10 = risque le plus élevé.
RATING_SCALE = [0.005, 0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.20, 0.35]

RECOMMENDATION_LABELS = {"ACCEPT": "Favorable", "REVIEW": "Examen requis", "REJECT": "Défavorable"}


# --------------------------------------------------------------------------
# Chargement des artefacts
# --------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _maybe_fetch_model_from_url() -> None:
    """
    Repli optionnel : si MODEL_URL (stockage objet interne, https) est
    configurée et que le fichier est absent, on le télécharge puis on vérifie
    son empreinte SHA-256 (MODEL_SHA256). Refus si l'empreinte manque ou
    diffère. En fonctionnement normal cette fonction ne fait rien.
    """
    model_url = getattr(settings, "MODEL_URL", "")
    if not model_url or MODEL_PATH.exists():
        return
    expected = getattr(settings, "MODEL_SHA256", "")
    if not expected:
        logger.error("MODEL_URL configurée sans MODEL_SHA256 : téléchargement refusé.")
        return
    if not model_url.lower().startswith("https://"):
        logger.error("MODEL_URL doit être une URL https://.")
        return

    import urllib.request

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = MODEL_PATH.with_suffix(".tmp")
    # Schéma https vérifié ci-dessus, intégrité vérifiée ci-dessous (SHA-256).
    urllib.request.urlretrieve(model_url, tmp_path)  # nosec B310
    actual = _sha256(tmp_path)
    if actual != expected:
        tmp_path.unlink(missing_ok=True)
        logger.error("Empreinte du modèle téléchargé invalide (attendu=%s, obtenu=%s).", expected, actual)
        return
    tmp_path.rename(MODEL_PATH)


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Lecture impossible : %s", path)
        return default


def load_model():
    if joblib is None:
        logger.error("joblib n'est pas installé : scoring indisponible.")
        return None
    _maybe_fetch_model_from_url()
    if not MODEL_PATH.exists():
        logger.error("Artefact modèle introuvable : %s", MODEL_PATH)
        return None

    metadata = _read_json(METADATA_PATH, {})
    expected_sha = metadata.get("sha256")
    if expected_sha and _sha256(MODEL_PATH) != expected_sha:
        # Intégrité : on refuse de scorer avec un binaire qui ne correspond
        # pas à la fiche de validation du modèle.
        logger.critical("L'empreinte de %s ne correspond pas à model_metadata.json : modèle refusé.", MODEL_PATH)
        return None
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        logger.exception("Échec du chargement du modèle depuis %s", MODEL_PATH)
        return None


def load_policy() -> dict:
    default = {"t_accept": 0.10, "t_reject": 0.30}
    raw = _read_json(POLICY_PATH, default)
    return {
        "t_accept": float(raw.get("t_accept", default["t_accept"])),
        "t_reject": float(raw.get("t_reject", default["t_reject"])),
    }


def _compute_model_version() -> str:
    version = _read_json(METADATA_PATH, {}).get("version")
    if version:
        return str(version)
    if MODEL_PATH.exists():
        return f"sha256:{_sha256(MODEL_PATH)[:12]}"
    return "unknown"


model = load_model()
policy = load_policy()
MODEL_VERSION = _compute_model_version()

_shap_explainer = None
if shap is not None and model is not None:
    try:
        _shap_explainer = shap.TreeExplainer(model.named_steps["classifier"])
    except Exception:
        logger.exception("Impossible d'initialiser l'explainer SHAP.")


def model_available() -> bool:
    return model is not None


def shap_available() -> bool:
    return _shap_explainer is not None


def get_model_version() -> str:
    return MODEL_VERSION


@lru_cache(maxsize=1)
def get_model_metadata() -> dict:
    return _read_json(METADATA_PATH, {})


@lru_cache(maxsize=1)
def get_reference_profile() -> dict:
    return _read_json(REFERENCE_PROFILE_PATH, {})


# --------------------------------------------------------------------------
# Variables du modèle
# --------------------------------------------------------------------------
def model_features(data: dict) -> pd.DataFrame:
    """
    Construit la ligne de variables attendue par le pipeline.

    `loan_percent_income` est RECALCULÉ (montant / revenu annuel) et jamais
    pris depuis une saisie : une variable déclarative non vérifiée ne doit
    pas pouvoir influencer le modèle.
    """
    income = float(data["annual_income"])
    amount = float(data["amount"])
    row = {
        "person_age": float(data["age"]),
        "person_income": income,
        "person_emp_length": float(data["employment_length"]),
        "loan_amnt": amount,
        "loan_int_rate": float(data["interest_rate"]),
        "loan_percent_income": round(amount / income, 2) if income > 0 else 0.0,
        "cb_person_cred_hist_length": float(data["credit_history_length"]),
        "person_home_ownership": str(data["home_ownership"]).strip().upper(),
        "loan_intent": str(data["purpose"]).strip().upper(),
        "loan_grade": str(data["loan_grade"]).strip().upper(),
        "cb_person_default_on_file": "Y" if data.get("prior_default") else "N",
    }
    return pd.DataFrame([row])


def predict_pd(data: dict) -> float:
    if model is None:
        raise FileNotFoundError("Modèle de scoring indisponible (artefact absent ou intégrité non vérifiée).")
    return float(model.predict_proba(model_features(data))[0][1])


def model_recommendation(pd_: float, t_accept: float | None = None, t_reject: float | None = None) -> str:
    t_accept = policy["t_accept"] if t_accept is None else t_accept
    t_reject = policy["t_reject"] if t_reject is None else t_reject
    if pd_ < t_accept:
        return "ACCEPT"
    if pd_ < t_reject:
        return "REVIEW"
    return "REJECT"


def internal_rating(pd_: float) -> int:
    for grade, upper in enumerate(RATING_SCALE, start=1):
        if pd_ < upper:
            return grade
    return len(RATING_SCALE) + 1


def explain(data: dict, top_n: int = 6) -> dict:
    """Contributions SHAP réelles (en log-odds) pour ce dossier."""
    if _shap_explainer is None or model is None:
        return {"enabled": False, "risk_up": [], "risk_down": []}
    try:
        X = model_features(data)
        pre = model.named_steps["preprocessor"]
        X_t = pre.transform(X)
        X_dense = X_t.toarray() if hasattr(X_t, "toarray") else np.asarray(X_t)
        names = list(pre.get_feature_names_out())
        values = _shap_explainer.shap_values(X_dense)
        if isinstance(values, list):
            values = values[-1]

        def humanize(raw: str, active: bool) -> str:
            base = raw.split("__", 1)[-1]
            for key, label in DISPLAY_NAMES.items():
                if base == key:
                    return label
                if base.startswith(key + "_"):
                    # Variable indicatrice : on distingue la modalité du
                    # client (=) d'une modalité absente qui pèse aussi (≠).
                    return f"{label} {'=' if active else '≠'} {base[len(key) + 1:]}"
            return base

        row = X_dense[0]
        contribs = [(n, float(v), bool(row[i])) for i, (n, v) in enumerate(zip(names, values[0]))]
        up = sorted((c for c in contribs if c[1] > 0), key=lambda c: -c[1])[:top_n]
        down = sorted((c for c in contribs if c[1] < 0), key=lambda c: c[1])[:top_n]
        fmt = lambda items: [  # noqa: E731
            {"feature": humanize(n, a), "impact": round(v, 4)} for n, v, a in items
        ]
        return {"enabled": True, "risk_up": fmt(up), "risk_down": fmt(down)}
    except Exception:
        logger.exception("Échec du calcul SHAP.")
        return {"enabled": False, "risk_up": [], "risk_down": []}


# --------------------------------------------------------------------------
# Évaluation complète d'un dossier
# --------------------------------------------------------------------------
def evaluate(data: dict) -> dict:
    """
    `data` attend les clés : age, annual_income, monthly_charges,
    home_ownership, employment_length, credit_history_length, prior_default,
    amount, duration_months, interest_rate, purpose, loan_grade.
    """
    pd_ = predict_pd(data)
    model_reco = model_recommendation(pd_)

    payment = finance.monthly_payment(data["amount"], data["interest_rate"], int(data["duration_months"]))
    dti = finance.debt_to_income_pct(data["annual_income"], data["monthly_charges"], payment)
    rav = finance.remaining_income(data["annual_income"], data["monthly_charges"], payment)
    lti = round(float(data["amount"]) / float(data["annual_income"]), 4) if float(data["annual_income"]) else 0

    rules = evaluate_rules(
        age=int(data["age"]),
        duration_months=int(data["duration_months"]),
        amount=data["amount"],
        annual_income=data["annual_income"],
        dti_pct=dti,
        remaining_income=rav,
        prior_default=bool(data.get("prior_default")),
    )
    recommendation = combine(model_reco, rules)
    lgd = get_policy()["lgd"]

    return {
        "pd": round(pd_, 6),
        "rating": internal_rating(pd_),
        "model_recommendation": model_reco,
        "recommendation": recommendation,
        "recommendation_label": RECOMMENDATION_LABELS[recommendation],
        "rules": [r.as_dict() for r in rules],
        "monthly_payment": payment,
        "total_interest": finance.total_interest(data["amount"], data["interest_rate"], int(data["duration_months"])),
        "debt_to_income": dti,
        "remaining_income": rav,
        "loan_to_income": lti,
        "expected_loss": finance.expected_loss(pd_, lgd, data["amount"]),
        "lgd": lgd,
        "thresholds": {"accept": policy["t_accept"], "reject": policy["t_reject"]},
        "model_version": MODEL_VERSION,
        "shap": explain(data),
    }
