"""
API interne (machine à machine) pour le SI bancaire.

    POST /api/v1/applications/             dépôt et scoring d'une demande
    GET  /api/v1/applications/<reference>/ état d'un dossier
    POST /api/score/                       (déprécié) contrat v1, conservé
                                           pour la compatibilité ascendante

Authentification : en-tête `X-API-Key` (comparaison à temps constant,
fail-closed si aucune clé n'est configurée). Limitation de débit par clé.
"""
import json
import logging
from decimal import Decimal

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

try:
    from django_ratelimit.decorators import ratelimit
except ImportError:  # pragma: no cover
    def ratelimit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from . import workflow
from .audit import get_client_ip, log_event
from .auth import is_valid_api_key
from .forms import ApiApplicationForm
from .models import AuditEvent, CreditApplication

logger = logging.getLogger("scoring")


def _json(data, status=200):
    return JsonResponse(data, status=status, json_dumps_params={"ensure_ascii": False},
                        encoder=_Encoder)


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, Decimal):
            return float(o)
        return super().default(o)


def _unauthorized(request):
    logger.warning("Appel API refusé (clé absente ou invalide) ip=%s", get_client_ip(request))
    log_event(AuditEvent.Action.API_REJECTED, request=request, actor_label="API",
              details={"path": request.path})
    return _json({"error": {"code": "unauthorized", "message": "Clé API absente ou invalide (X-API-Key)."}}, 401)


def _parse(request):
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None, _json({"error": {"code": "invalid_json", "message": "Corps JSON invalide."}}, 400)
    if not isinstance(payload, dict):
        return None, _json({"error": {"code": "invalid_json", "message": "Un objet JSON est attendu."}}, 400)
    return payload, None


def serialize(app: CreditApplication) -> dict:
    return {
        "reference": app.reference,
        "customer_reference": app.customer.reference,
        "created_at": app.created_at.isoformat(),
        "status": app.status,
        "status_label": app.get_status_display(),
        "loan": {
            "amount": app.amount,
            "duration_months": app.duration_months,
            "interest_rate": app.interest_rate,
            "monthly_payment": app.monthly_payment,
            "purpose": app.purpose,
        },
        "assessment": {
            "probability_of_default": round(app.probability, 6),
            "internal_rating": app.rating,
            "model_recommendation": app.model_recommendation,
            "recommendation": app.recommendation,
            "recommendation_label": app.get_recommendation_display(),
            "debt_to_income_pct": app.debt_to_income,
            "remaining_income_monthly": app.remaining_income,
            "expected_loss": app.expected_loss,
            "policy_rules": app.rule_results,
            "explanation": app.explanation,
            "model_version": app.model_version,
        },
        "decision": {
            "final": app.status if app.is_final else None,
            "is_override": app.is_override,
            "decided_at": app.decided_at.isoformat() if app.decided_at else None,
            "validated_at": app.validated_at.isoformat() if app.validated_at else None,
        },
    }


def _create(request, data):
    form = ApiApplicationForm(data)
    if not form.is_valid():
        return None, _json({"error": {"code": "validation_error", "message": "Données invalides.",
                                      "fields": form.errors.get_json_data()}}, 400)
    try:
        app = workflow.submit_application(form.cleaned_data, user=None, request=request,
                                          source=CreditApplication.Source.API)
    except FileNotFoundError:
        logger.exception("Modèle indisponible (API)")
        return None, _json({"error": {"code": "model_unavailable", "message": "Moteur de scoring indisponible."}}, 503)
    except Exception:
        logger.exception("Erreur pendant le scoring (API)")
        return None, _json({"error": {"code": "internal_error", "message": "Erreur interne."}}, 500)
    return app, None


@csrf_exempt
@require_http_methods(["POST"])
@ratelimit(key="header:x-api-key", rate="120/m", block=True)
def applications(request):
    if not is_valid_api_key(request):
        return _unauthorized(request)
    payload, error = _parse(request)
    if error:
        return error
    app, error = _create(request, payload)
    if error:
        return error
    response = _json(serialize(app), 201)
    response["Location"] = f"/api/v1/applications/{app.reference}/"
    return response


@csrf_exempt
@require_http_methods(["GET"])
@ratelimit(key="header:x-api-key", rate="300/m", block=True)
def application_detail(request, reference):
    if not is_valid_api_key(request):
        return _unauthorized(request)
    app = CreditApplication.objects.select_related("customer").filter(reference=reference).first()
    if app is None:
        return _json({"error": {"code": "not_found", "message": "Dossier introuvable."}}, 404)
    return _json(serialize(app))


@csrf_exempt
@require_http_methods(["POST"])
@ratelimit(key="header:x-api-key", rate="60/m", block=True)
def legacy_score(request):
    """Contrat v1 (déprécié) : traduit l'ancien schéma vers le nouveau."""
    if not is_valid_api_key(request):
        return _unauthorized(request)
    payload, error = _parse(request)
    if error:
        return error
    try:
        income = float(payload.get("person_income", 0))
        debt_ratio = float(payload.get("debt_ratio", 0))
    except (TypeError, ValueError):
        income, debt_ratio = 0, 0
    data = {
        "customer_reference": payload.get("client_number", ""),
        "age": payload.get("person_age"),
        "annual_income": payload.get("person_income"),
        # Le taux d'endettement global déclaré est converti en charges mensuelles.
        "monthly_charges": round(income / 12 * debt_ratio / 100, 2),
        "home_ownership": payload.get("person_home_ownership"),
        "employment_length": payload.get("person_emp_length"),
        "credit_history_length": payload.get("cb_person_cred_hist_length"),
        "prior_default": payload.get("cb_person_default_on_file", 0),
        "amount": payload.get("loan_amnt"),
        "duration_months": payload.get("duration_months", 36),
        "interest_rate": payload.get("loan_int_rate"),
        "purpose": payload.get("loan_intent"),
        "loan_grade": payload.get("loan_grade"),
    }
    app, error = _create(request, data)
    if error:
        return error
    labels = {"ACCEPT": "Accepté", "REVIEW": "À examiner", "REJECT": "Refusé"}
    response = _json({
        "reference": app.reference,
        "client_number": app.customer.reference,
        "probability": app.probability_pct,
        "decision_code": app.recommendation,
        "decision": labels[app.recommendation],
        "rating": app.rating,
        "model_version": app.model_version,
        "policy_rules": app.rule_results,
        "shap": app.explanation,
    })
    response["Deprecation"] = "true"
    response["Link"] = '</api/v1/applications/>; rel="successor-version"'
    return response
