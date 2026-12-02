"""
Workflow de décision d'un dossier de crédit.

    [saisie] ──scoring──▶ PENDING_DECISION ──analyste──▶ APPROVED / REJECTED
                                │
                                └─ dérogation ou montant hors délégation
                                        ▼
                             PENDING_VALIDATION ──risk manager (≠ analyste)──▶ APPROVED / REJECTED

Principes :
- Aucune décision n'est entièrement automatisée (RGPD art. 22) : le moteur
  produit une *recommandation*, un humain habilité statue.
- Contrôle des 4 yeux : toute dérogation à la recommandation et tout montant
  hors délégation analyste sont validés par une seconde personne habilitée,
  distincte de l'analyste.
- Tout refus et toute dérogation doivent être motivés (traçabilité, droit du
  client à connaître les motifs).
- Chaque transition est journalisée dans le journal d'audit chaîné.
"""
from __future__ import annotations

from decimal import Decimal

from django.core.exceptions import PermissionDenied, ValidationError
from django.db import transaction
from django.utils import timezone

from . import services
from .audit import get_client_ip, log_event
from .models import AuditEvent, CreditApplication, Customer
from .rules import get_policy

APPROVED = CreditApplication.Status.APPROVED
REJECTED = CreditApplication.Status.REJECTED


@transaction.atomic
def submit_application(data: dict, *, user=None, request=None, source=CreditApplication.Source.WEB) -> CreditApplication:
    """Crée (ou rattache) le client, score le dossier et le persiste."""
    customer, created = Customer.objects.get_or_create(
        reference=data["customer_reference"].strip().upper(),
        defaults={
            "last_name": data.get("last_name", ""),
            "first_name": data.get("first_name", ""),
            "email": data.get("email", ""),
        },
    )
    if not created:
        changed = False
        for field in ("last_name", "first_name", "email"):
            if data.get(field) and getattr(customer, field) != data[field]:
                setattr(customer, field, data[field])
                changed = True
        if changed:
            customer.save()

    result = services.evaluate(data)

    app = CreditApplication.objects.create(
        customer=customer,
        age=data["age"],
        annual_income=Decimal(str(data["annual_income"])),
        monthly_charges=Decimal(str(data.get("monthly_charges") or 0)),
        home_ownership=data["home_ownership"],
        employment_length=data["employment_length"],
        credit_history_length=data["credit_history_length"],
        prior_default=bool(data.get("prior_default")),
        amount=Decimal(str(data["amount"])),
        duration_months=data["duration_months"],
        interest_rate=Decimal(str(data["interest_rate"])),
        purpose=data["purpose"],
        loan_grade=data["loan_grade"],
        probability=result["pd"],
        rating=result["rating"],
        model_recommendation=result["model_recommendation"],
        recommendation=result["recommendation"],
        rule_results=result["rules"],
        explanation=result["shap"],
        monthly_payment=result["monthly_payment"],
        debt_to_income=result["debt_to_income"],
        remaining_income=result["remaining_income"],
        expected_loss=result["expected_loss"],
        model_version=result["model_version"],
        source=source,
        request_ip=get_client_ip(request),
        created_by=user,
    )
    log_event(
        AuditEvent.Action.APPLICATION_CREATED,
        request=request,
        user=user,
        actor_label=None if user else "API",
        object_ref=app.reference,
        details={
            "customer": customer.reference,
            "amount": str(app.amount),
            "pd": round(app.probability, 4),
            "rating": app.rating,
            "recommendation": app.recommendation,
            "rules": [r["code"] for r in app.rule_results],
            "model_version": app.model_version,
            "source": str(source),
        },
    )
    return app


def is_override(recommendation: str, decision: str) -> bool:
    return (decision == APPROVED and recommendation == "REJECT") or (
        decision == REJECTED and recommendation == "ACCEPT"
    )


def requires_validation(app: CreditApplication, decision: str) -> bool:
    if is_override(app.recommendation, decision):
        return True
    return decision == APPROVED and float(app.amount) > get_policy()["analyst_delegation_limit"]


@transaction.atomic
def decide(app: CreditApplication, *, user, decision: str, comment: str, request=None) -> CreditApplication:
    app = CreditApplication.objects.select_for_update().get(pk=app.pk)
    if not user.has_perm("scoring.decide_application"):
        raise PermissionDenied("Vous n'êtes pas habilité à statuer sur un dossier.")
    if app.status != CreditApplication.Status.PENDING_DECISION:
        raise ValidationError("Ce dossier n'est pas en attente de décision.")
    if decision not in (APPROVED, REJECTED):
        raise ValidationError("Décision invalide.")

    override = is_override(app.recommendation, decision)
    comment = (comment or "").strip()
    if (decision == REJECTED or override) and len(comment) < 15:
        raise ValidationError("Une motivation d'au moins 15 caractères est obligatoire pour un refus ou une dérogation.")

    app.proposed_decision = decision
    app.decision_comment = comment
    app.decided_by = user
    app.decided_at = timezone.now()
    app.is_override = override
    app.status = CreditApplication.Status.PENDING_VALIDATION if requires_validation(app, decision) else decision
    app.save()

    log_event(
        AuditEvent.Action.DECISION_PROPOSED,
        request=request,
        user=user,
        object_ref=app.reference,
        details={"decision": decision, "override": override, "new_status": app.status, "comment": comment},
    )
    return app


@transaction.atomic
def validate(app: CreditApplication, *, user, decision: str, comment: str, request=None) -> CreditApplication:
    app = CreditApplication.objects.select_for_update().get(pk=app.pk)
    if not user.has_perm("scoring.validate_application"):
        raise PermissionDenied("Vous n'êtes pas habilité à valider un dossier.")
    if app.status != CreditApplication.Status.PENDING_VALIDATION:
        raise ValidationError("Ce dossier n'est pas en attente de validation.")
    if app.decided_by_id == user.pk:
        raise PermissionDenied("Contrôle des 4 yeux : vous ne pouvez pas valider votre propre décision.")
    if decision not in (APPROVED, REJECTED):
        raise ValidationError("Décision invalide.")
    comment = (comment or "").strip()
    if decision != app.proposed_decision and len(comment) < 15:
        raise ValidationError("Une motivation d'au moins 15 caractères est obligatoire pour infirmer la proposition.")

    app.status = decision
    app.validated_by = user
    app.validated_at = timezone.now()
    app.validation_comment = comment
    app.save()

    log_event(
        AuditEvent.Action.VALIDATION,
        request=request,
        user=user,
        object_ref=app.reference,
        details={
            "decision": decision,
            "confirms_proposal": decision == app.proposed_decision,
            "comment": comment,
        },
    )
    return app
