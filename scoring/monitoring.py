"""
Monitoring du modèle en production (gestion du risque de modèle).

Le Population Stability Index compare la distribution observée sur les
dossiers récents à celle de la population d'entraînement :

    PSI = Σ (obs_i − ref_i) × ln(obs_i / ref_i)

Seuils usuels du secteur : < 0,10 stable · 0,10–0,25 dérive modérée à
surveiller · > 0,25 dérive significative (revue / ré-entraînement).
"""
from __future__ import annotations

import math
from datetime import timedelta

from django.db.models import Avg, Count, F, Q
from django.utils import timezone

from .models import CreditApplication
from .services import get_model_metadata, get_reference_profile

EPS = 1e-4
MIN_SAMPLE = 30

# variable du modèle -> champ du dossier
FIELD_MAP = {
    "person_age": "age",
    "person_income": "annual_income",
    "person_emp_length": "employment_length",
    "loan_amnt": "amount",
    "loan_int_rate": "interest_rate",
    "cb_person_cred_hist_length": "credit_history_length",
}
CATEGORICAL_MAP = {
    "person_home_ownership": "home_ownership",
    "loan_intent": "purpose",
    "loan_grade": "loan_grade",
}
LABELS = {
    "person_age": "Âge",
    "person_income": "Revenu annuel",
    "person_emp_length": "Ancienneté emploi",
    "loan_amnt": "Montant",
    "loan_int_rate": "Taux d'intérêt",
    "loan_percent_income": "Ratio prêt / revenu",
    "cb_person_cred_hist_length": "Historique de crédit",
    "person_home_ownership": "Logement",
    "loan_intent": "Objet du prêt",
    "loan_grade": "Cotation",
    "score": "Score (PD)",
}


def psi(expected: list[float], observed: list[float]) -> float:
    total = 0.0
    for e, o in zip(expected, observed):
        e, o = max(e, EPS), max(o, EPS)
        total += (o - e) * math.log(o / e)
    return round(total, 4)


def _bucketize(values: list[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) + 1)
    for v in values:
        idx = 0
        while idx < len(edges) and v > edges[idx]:
            idx += 1
        counts[idx] += 1
    n = len(values) or 1
    return [c / n for c in counts]


def status_of(value: float) -> str:
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "watch"
    return "drift"


def compute_drift(days: int = 90) -> dict:
    ref = get_reference_profile()
    since = timezone.now() - timedelta(days=days)
    qs = CreditApplication.objects.filter(created_at__gte=since).exclude(source=CreditApplication.Source.LEGACY)
    n = qs.count()
    report = {"days": days, "n": n, "enough_data": n >= MIN_SAMPLE, "features": [], "available": bool(ref)}
    if not ref or n == 0:
        return report

    rows = list(qs.values(*FIELD_MAP.values(), *CATEGORICAL_MAP.values(), "probability"))

    def add(name, value, kind):
        report["features"].append({"name": name, "label": LABELS.get(name, name), "psi": value,
                                   "status": status_of(value), "kind": kind})

    for feat, field in FIELD_MAP.items():
        spec = ref["numeric"].get(feat)
        if spec:
            obs = _bucketize([float(r[field]) for r in rows], spec["edges"])
            add(feat, psi(spec["proportions"], obs), "Numérique")

    spec = ref["numeric"].get("loan_percent_income")
    if spec:
        lpi = [round(float(r["amount"]) / float(r["annual_income"]), 2) for r in rows if float(r["annual_income"])]
        add("loan_percent_income", psi(spec["proportions"], _bucketize(lpi, spec["edges"])), "Numérique")

    for feat, field in CATEGORICAL_MAP.items():
        spec = ref["categorical"].get(feat)
        if spec:
            cats = list(spec.keys())
            obs = [sum(1 for r in rows if r[field] == c) / n for c in cats]
            add(feat, psi([spec[c] for c in cats], obs), "Catégorielle")

    score_spec = ref.get("score")
    if score_spec:
        obs = _bucketize([r["probability"] for r in rows], score_spec["edges"])
        report["score_psi"] = psi(score_spec["proportions"], obs)
        report["score_status"] = status_of(report["score_psi"])
        report["mean_pd_ref"] = score_spec["mean_pd"]
        report["mean_pd_obs"] = round(sum(r["probability"] for r in rows) / n, 4)

    report["features"].sort(key=lambda f: -f["psi"])
    return report


def decision_stats(days: int = 90) -> dict:
    since = timezone.now() - timedelta(days=days)
    qs = CreditApplication.objects.filter(created_at__gte=since).exclude(source=CreditApplication.Source.LEGACY)
    agg = qs.aggregate(
        n=Count("id"),
        accept=Count("id", filter=Q(model_recommendation="ACCEPT")),
        review=Count("id", filter=Q(model_recommendation="REVIEW")),
        reject=Count("id", filter=Q(model_recommendation="REJECT")),
        decided=Count("id", filter=Q(decided_by__isnull=False)),
        overrides=Count("id", filter=Q(is_override=True)),
        rules_escalated=Count("id", filter=~Q(recommendation=F("model_recommendation"))),
        avg_pd=Avg("probability"),
    )
    n = agg["n"] or 0
    meta = get_model_metadata().get("policy", {})

    def rate(x):
        return round(100 * x / n, 1) if n else 0.0

    zones = []
    for key, label, tone in (("accept", "Favorable", "ok"), ("review", "Examen requis", "warn"),
                             ("reject", "Défavorable", "bad")):
        observed = rate(agg[key])
        expected = round(100 * meta.get(f"{key}_rate", 0), 1)
        zones.append({"label": label, "tone": tone, "observed": observed, "expected": expected,
                      "delta": round(observed - expected, 1)})
    return {
        "n": n,
        "zones": zones,
        "override_rate": round(100 * agg["overrides"] / agg["decided"], 1) if agg["decided"] else 0.0,
        "rules_escalation_rate": rate(agg["rules_escalated"]),
        "avg_pd": round(100 * (agg["avg_pd"] or 0), 2),
    }

