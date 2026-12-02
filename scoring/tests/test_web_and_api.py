import json

import pytest
from django.test import override_settings
from django.urls import reverse

from scoring import workflow
from scoring.forms import CreditApplicationForm
from scoring.models import AuditEvent, CreditApplication

from .conftest import RISKY, VALID

pytestmark = pytest.mark.django_db
API_KEY = "test-api-key-0123456789abcdef0123456789"


def form_payload(**overrides):
    data = {k: ("1" if v is True else "0" if v is False else v) for k, v in VALID.items()}
    data["consent"] = "on"
    data.update(overrides)
    return data


# ---------------------------------------------------------------- Formulaire
def test_form_valid():
    assert CreditApplicationForm(form_payload()).is_valid()


@pytest.mark.parametrize("field,value", [
    ("age", 15), ("interest_rate", 40), ("customer_reference", "x"), ("duration_months", 13),
])
def test_form_rejects_invalid_values(field, value):
    assert not CreditApplicationForm(form_payload(**{field: value})).is_valid()


def test_form_coherence_rules():
    f = CreditApplicationForm(form_payload(age=20, employment_length=10))
    assert not f.is_valid() and "employment_length" in f.errors
    f = CreditApplicationForm(form_payload(annual_income=12000, monthly_charges=1500))
    assert not f.is_valid() and "monthly_charges" in f.errors


def test_form_requires_gdpr_consent():
    data = form_payload()
    del data["consent"]
    assert "consent" in CreditApplicationForm(data).errors


# ---------------------------------------------------------------- Accès / RBAC
def test_pages_require_login(client):
    for name in ("dashboard", "application_list", "application_new", "monitoring", "audit_log"):
        response = client.get(reverse(name))
        assert response.status_code == 302 and "/login/" in response.url


def test_role_based_access(client, analyst, risk, auditor):
    client.force_login(analyst)
    assert client.get(reverse("application_new")).status_code == 200
    assert client.get(reverse("audit_log")).status_code == 403
    assert client.get(reverse("validation_queue")).status_code == 403

    client.force_login(risk)
    assert client.get(reverse("validation_queue")).status_code == 200
    assert client.get(reverse("monitoring")).status_code == 200
    assert client.get(reverse("application_new")).status_code == 403

    client.force_login(auditor)
    assert client.get(reverse("audit_log")).status_code == 200
    assert client.get(reverse("application_new")).status_code == 403


def test_full_web_flow(client, analyst):
    client.force_login(analyst)
    response = client.post(reverse("application_new"), form_payload())
    app = CreditApplication.objects.get()
    assert response.status_code == 302 and response.url.endswith(f"/{app.reference}/")

    detail = client.get(reverse("application_detail", args=[app.reference]))
    assert detail.status_code == 200
    assert "Content-Security-Policy" in detail
    assert detail["Cache-Control"] == "no-store"

    client.post(reverse("application_decide", args=[app.reference]), {"decision": "APPROVED", "comment": ""})
    app.refresh_from_db()
    assert app.status == CreditApplication.Status.APPROVED

    pdf = client.get(reverse("application_report", args=[app.reference]))
    assert pdf.status_code == 200 and pdf["Content-Type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    assert b"Carlito" in pdf.content  # police embarquée, rendu identique partout


def test_dashboard_list_and_exports_render(client, analyst, risk, auditor):
    workflow.submit_application(VALID, user=analyst)
    workflow.submit_application(RISKY, user=analyst)
    client.force_login(analyst)
    assert client.get(reverse("dashboard")).status_code == 200
    assert client.get(reverse("application_list"), {"q": "CLT", "status": "PENDING_DECISION"}).status_code == 200
    csv = client.get(reverse("export_csv"))
    assert csv.status_code == 200 and b"DOS-" in csv.content
    assert AuditEvent.objects.filter(action=AuditEvent.Action.EXPORT).exists()
    client.force_login(auditor)
    body = client.get(reverse("audit_log")).content.decode()
    assert "Chaîne intègre" in body
    client.force_login(risk)
    assert client.get(reverse("monitoring")).status_code == 200


@pytest.mark.parametrize("role", ["analyst", "risk", "auditor"])
def test_logout_button_for_every_role(client, role, request):
    user = request.getfixturevalue(role)
    client.force_login(user)
    page = client.get(reverse("dashboard")).content.decode()
    assert f'action="{reverse("logout")}"' in page and "Se déconnecter" in page
    response = client.post(reverse("logout"))
    assert response.status_code == 302 and response.url == reverse("login")
    assert client.get(reverse("dashboard")).status_code == 302
    assert AuditEvent.objects.filter(action=AuditEvent.Action.LOGOUT, actor=user).exists()


def test_login_events_are_audited(client, analyst):
    client.post(reverse("login"), {"username": "ana", "password": "mauvais"})
    client.post(reverse("login"), {"username": "ana", "password": "Pwd-test-12345!"})
    actions = set(AuditEvent.objects.values_list("action", flat=True))
    assert {AuditEvent.Action.LOGIN_FAILED, AuditEvent.Action.LOGIN} <= actions
    assert "Pwd-test" not in json.dumps(list(AuditEvent.objects.values_list("details", flat=True)))


# ---------------------------------------------------------------- API
def api_post(client, url, payload, key=API_KEY):
    headers = {"HTTP_X_API_KEY": key} if key else {}
    return client.post(url, data=json.dumps(payload), content_type="application/json", **headers)


@override_settings(SCORING_API_KEY=API_KEY)
def test_api_requires_valid_key(client):
    url = reverse("api_applications")
    assert api_post(client, url, VALID, key=None).status_code == 401
    assert api_post(client, url, VALID, key="wrong").status_code == 401
    assert AuditEvent.objects.filter(action=AuditEvent.Action.API_REJECTED).count() == 2


@override_settings(SCORING_API_KEY="")
def test_api_fails_closed_without_configured_key(client):
    assert api_post(client, reverse("api_applications"), VALID, key="").status_code == 401


@override_settings(SCORING_API_KEY=API_KEY)
def test_api_v1_create_and_read(client):
    response = api_post(client, reverse("api_applications"), VALID)
    assert response.status_code == 201
    body = response.json()
    ref = body["reference"]
    assert response["Location"].endswith(f"/{ref}/")
    assert body["assessment"]["recommendation"] in {"ACCEPT", "REVIEW", "REJECT"}
    assert 1 <= body["assessment"]["internal_rating"] <= 10
    assert CreditApplication.objects.get(reference=ref).source == "API"

    got = client.get(reverse("api_application_detail", args=[ref]), HTTP_X_API_KEY=API_KEY)
    assert got.status_code == 200 and got.json()["status"] == "PENDING_DECISION"
    assert client.get(reverse("api_application_detail", args=["DOS-0"]), HTTP_X_API_KEY=API_KEY).status_code == 404


@override_settings(SCORING_API_KEY=API_KEY)
def test_api_validation_errors(client):
    response = api_post(client, reverse("api_applications"), {**VALID, "age": 5})
    assert response.status_code == 400
    assert "age" in response.json()["error"]["fields"]
    bad = client.post(reverse("api_applications"), data="{not json", content_type="application/json",
                      HTTP_X_API_KEY=API_KEY)
    assert bad.status_code == 400


@override_settings(SCORING_API_KEY=API_KEY)
def test_legacy_endpoint_remains_compatible(client):
    legacy = {
        "client_number": "CLT-API-0001", "loan_amnt": 10000, "person_income": 35000, "loan_int_rate": 9.5,
        "debt_ratio": 20, "person_age": 30, "person_home_ownership": "RENT", "person_emp_length": 5,
        "loan_intent": "PERSONAL", "cb_person_default_on_file": 0, "cb_person_cred_hist_length": 4,
        "loan_grade": "B",
    }
    response = api_post(client, reverse("api_score"), legacy)
    assert response.status_code == 200
    assert response["Deprecation"] == "true"
    body = response.json()
    assert body["decision_code"] in {"ACCEPT", "REVIEW", "REJECT"} and 0 <= body["probability"] <= 100
    app = CreditApplication.objects.get(reference=body["reference"])
    assert float(app.monthly_charges) == pytest.approx(35000 / 12 * 0.2, abs=0.01)


def test_healthz(client):
    response = client.get(reverse("healthz"))
    assert response.status_code == 200 and response.json()["model_loaded"] is True


# ---------------------------------------------------------------- Mode démonstration
def test_login_page_hides_demo_accounts_by_default(client):
    body = client.get(reverse("login")).content.decode()
    assert "data-demo-user" not in body


@override_settings(DEMO_MODE=True, DEMO_PASSWORD="Demo-Test-1")
def test_demo_mode_shows_accounts_and_masks_ip(client, analyst):
    body = client.get(reverse("login")).content.decode()
    assert 'data-demo-user="analyste"' in body and "Demo-Test-1" in body
    client.post(reverse("login"), {"username": "ana", "password": "Pwd-test-12345!"}, REMOTE_ADDR="203.0.113.9")
    assert not AuditEvent.objects.filter(ip__isnull=False).exists()


def test_seed_demo_if_empty_is_idempotent(monkeypatch, settings):
    from django.core.management import call_command
    settings.DEBUG = False
    monkeypatch.setenv("DEMO_PASSWORD", "Demo-Test-2")
    call_command("seed_demo", "--force", "--if-empty", "--applications", "3")
    call_command("seed_demo", "--force", "--if-empty", "--applications", "3")
    assert CreditApplication.objects.count() == 3
    from django.contrib.auth import authenticate
    assert authenticate(username="risk", password="Demo-Test-2") is not None
