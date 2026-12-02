"""
Moteur de règles d'octroi (politique de crédit).

Le score statistique n'est qu'un des éléments de la décision : la politique
de crédit de l'établissement impose des règles déterministes, auditables et
indépendantes du modèle (normes prudentielles, domaine de validité du
modèle, règles de bon sens). Chaque règle renvoie une sévérité :

    INFO    information pour l'analyste, sans effet sur la recommandation
    REVIEW  impose au minimum un examen manuel
    REJECT  impose une recommandation de refus

La recommandation finale est la plus sévère entre celle du modèle et celles
des règles : une règle ne peut jamais *assouplir* le score.

Les seuils sont paramétrables via `settings.CREDIT_POLICY`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal

from django.conf import settings

SEVERITY_ORDER = {"INFO": 0, "ACCEPT": 0, "REVIEW": 1, "REJECT": 2}

DEFAULT_POLICY = {
    "max_dti_review": 35.0,          # Taux d'effort max (recommandation HCSF)
    "max_dti_reject": 50.0,          # Au-delà : surendettement manifeste
    "min_remaining_income": 800.0,   # Reste à vivre mensuel minimal (€)
    "max_age_at_maturity": 75,       # Âge maximal en fin de prêt
    "model_max_amount": 35000.0,     # Bornes du domaine d'entraînement du modèle
    "model_max_loan_to_income": 0.83,
    "lgd": 0.45,                     # LGD réglementaire F-IRB, créance non garantie
    "analyst_delegation_limit": 25000.0,
}


def get_policy() -> dict:
    return {**DEFAULT_POLICY, **getattr(settings, "CREDIT_POLICY", {})}


@dataclass(frozen=True)
class RuleResult:
    code: str
    label: str
    severity: str
    detail: str

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate_rules(*, age: int, duration_months: int, amount, annual_income,
                   dti_pct: Decimal, remaining_income: Decimal, prior_default: bool) -> list[RuleResult]:
    p = get_policy()
    results: list[RuleResult] = []

    dti = float(dti_pct)
    if dti > p["max_dti_reject"]:
        results.append(RuleResult(
            "R01", "Taux d'effort excessif", "REJECT",
            f"Taux d'effort après crédit de {dti:.1f} % (> {p['max_dti_reject']:.0f} %).",
        ))
    elif dti > p["max_dti_review"]:
        results.append(RuleResult(
            "R01", "Taux d'effort supérieur à la norme", "REVIEW",
            f"Taux d'effort après crédit de {dti:.1f} % (> {p['max_dti_review']:.0f} %, recommandation HCSF).",
        ))

    rav = float(remaining_income)
    if rav < p["min_remaining_income"]:
        results.append(RuleResult(
            "R02", "Reste à vivre insuffisant", "REVIEW",
            f"Reste à vivre mensuel de {rav:,.0f} € (< {p['min_remaining_income']:,.0f} €).".replace(",", " "),
        ))

    age_end = age + duration_months / 12
    if age_end > p["max_age_at_maturity"]:
        results.append(RuleResult(
            "R03", "Âge en fin de prêt", "REVIEW",
            f"L'emprunteur aura {age_end:.0f} ans à l'échéance (> {p['max_age_at_maturity']} ans) : "
            "couverture assurance à vérifier.",
        ))

    if prior_default:
        results.append(RuleResult(
            "R04", "Incident de paiement antérieur", "REVIEW",
            "Défaut antérieur déclaré : consultation du FICP et analyse manuelle requises.",
        ))

    income = float(annual_income) or 1.0
    if float(amount) > p["model_max_amount"] or float(amount) / income > p["model_max_loan_to_income"]:
        results.append(RuleResult(
            "R05", "Hors domaine de validité du modèle", "REVIEW",
            "Les caractéristiques du dossier sortent du périmètre sur lequel le modèle a été "
            "entraîné et validé : le score doit être considéré comme indicatif.",
        ))

    if float(amount) > p["analyst_delegation_limit"]:
        results.append(RuleResult(
            "R06", "Montant hors délégation analyste", "INFO",
            f"Montant supérieur à la délégation analyste ({p['analyst_delegation_limit']:,.0f} €) : "
            "validation par un risk manager requise.".replace(",", " "),
        ))

    return results


def combine(model_recommendation: str, rules: list[RuleResult]) -> str:
    """Recommandation finale = la plus sévère entre modèle et règles."""
    worst = model_recommendation
    for r in rules:
        if r.severity in ("REVIEW", "REJECT") and SEVERITY_ORDER[r.severity] > SEVERITY_ORDER[worst]:
            worst = r.severity
    return worst
