import pytest
from django.core.exceptions import PermissionDenied, ValidationError

from scoring import workflow
from scoring.audit import verify_chain
from scoring.models import AuditEvent, CreditApplication, Customer

from .conftest import RISKY, VALID

pytestmark = pytest.mark.django_db
S = CreditApplication.Status


def test_submit_creates_customer_application_and_audit(analyst):
    app = workflow.submit_application(VALID, user=analyst)
    assert app.reference.startswith("DOS-")
    assert app.status == S.PENDING_DECISION
    assert Customer.objects.get(reference="CLT-0001").applications.count() == 1
    assert AuditEvent.objects.filter(object_ref=app.reference, action=AuditEvent.Action.APPLICATION_CREATED).exists()


def test_references_are_sequential(analyst):
    a = workflow.submit_application(VALID, user=analyst)
    b = workflow.submit_application({**VALID, "customer_reference": "CLT-9"}, user=analyst)
    assert int(b.reference[-6:]) == int(a.reference[-6:]) + 1


def test_analyst_approves_within_delegation(analyst):
    app = workflow.submit_application(VALID, user=analyst)
    app = workflow.decide(app, user=analyst, decision=S.APPROVED, comment="")
    assert app.status == S.APPROVED
    assert not app.is_override


def test_rejection_requires_motivation(analyst):
    app = workflow.submit_application(VALID, user=analyst)
    with pytest.raises(ValidationError):
        workflow.decide(app, user=analyst, decision=S.REJECTED, comment="non")


def test_override_goes_to_four_eyes_validation(analyst, risk, risk2):
    app = workflow.submit_application(RISKY, user=analyst)
    assert app.recommendation == "REJECT"
    app = workflow.decide(app, user=analyst, decision=S.APPROVED,
                          comment="Caution solidaire et apport personnel significatif.")
    assert app.status == S.PENDING_VALIDATION and app.is_override

    app = workflow.validate(app, user=risk, decision=S.REJECTED, comment="Refus confirmé en comité de crédit.")
    assert app.status == S.REJECTED
    assert app.validated_by == risk


def test_amount_above_delegation_requires_validation(analyst):
    app = workflow.submit_application({**VALID, "amount": 30000, "annual_income": 120000}, user=analyst)
    app = workflow.decide(app, user=analyst, decision=S.APPROVED, comment="")
    assert app.status == S.PENDING_VALIDATION


def test_four_eyes_forbids_self_validation(analyst, risk):
    # un risk manager à qui l'on donnerait aussi le droit de décider ne peut pas valider sa propre décision
    from django.contrib.auth.models import Permission

    risk.user_permissions.add(Permission.objects.get(codename="decide_application"))
    risk = type(risk).objects.get(pk=risk.pk)
    app = workflow.submit_application(RISKY, user=analyst)
    app = workflow.decide(app, user=risk, decision=S.APPROVED, comment="Dossier connu, garanties solides.")
    with pytest.raises(PermissionDenied):
        workflow.validate(app, user=risk, decision=S.APPROVED, comment="")


def test_analyst_cannot_validate_and_auditor_cannot_decide(analyst, analyst2, auditor):
    app = workflow.submit_application(RISKY, user=analyst)
    with pytest.raises(PermissionDenied):
        workflow.decide(app, user=auditor, decision=S.REJECTED, comment="Je ne suis pas habilité à ceci.")
    app = workflow.decide(app, user=analyst, decision=S.APPROVED, comment="Dérogation motivée par des garanties.")
    with pytest.raises(PermissionDenied):
        workflow.validate(app, user=analyst2, decision=S.APPROVED, comment="")


def test_cannot_decide_twice(analyst):
    app = workflow.submit_application(VALID, user=analyst)
    workflow.decide(app, user=analyst, decision=S.APPROVED, comment="")
    with pytest.raises(ValidationError):
        workflow.decide(app, user=analyst, decision=S.REJECTED, comment="Changement d'avis tardif sur le dossier.")


def test_audit_chain_is_tamper_evident(analyst):
    app = workflow.submit_application(VALID, user=analyst)
    workflow.decide(app, user=analyst, decision=S.APPROVED, comment="")
    ok, count, _ = verify_chain()
    assert ok and count >= 2

    # Falsification directe en base (contournant l'ORM) -> détectée
    AuditEvent.objects.filter(action=AuditEvent.Action.DECISION_PROPOSED).update(details={"decision": "REJECTED"})
    ok, _, broken = verify_chain()
    assert not ok and broken.action == AuditEvent.Action.DECISION_PROPOSED


def test_audit_events_are_append_only(analyst):
    workflow.submit_application(VALID, user=analyst)
    event = AuditEvent.objects.first()
    with pytest.raises(PermissionDenied):
        event.save()
    with pytest.raises(PermissionDenied):
        event.delete()
