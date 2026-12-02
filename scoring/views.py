import csv
import logging
from datetime import datetime, time, timedelta
from decimal import Decimal

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required, permission_required
from django.contrib.auth.views import LoginView
from django.core.exceptions import PermissionDenied, ValidationError
from django.core.paginator import Paginator
from django.db import connection
from django.db.models import Avg, Count, ExpressionWrapper, F, FloatField, Q, Sum
from django.db.models.functions import TruncDate
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.utils.decorators import method_decorator
from django.views.decorators.http import require_POST

try:
    from django_ratelimit.decorators import ratelimit
except ImportError:  # pragma: no cover
    def ratelimit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from . import finance, monitoring, services, workflow
from .audit import log_event, verify_chain
from .forms import ApplicationFilterForm, CreditApplicationForm, DecisionForm
from .models import AuditEvent, CreditApplication
from .reports import application_pdf
from .rules import get_policy

logger = logging.getLogger("scoring")

perm = lambda codename: permission_required(f"scoring.{codename}", raise_exception=True)  # noqa: E731

Status = CreditApplication.Status


# --------------------------------------------------------------------------
# Authentification
# --------------------------------------------------------------------------
@method_decorator(ratelimit(key="ip", rate="10/m", method="POST", block=True), name="post")
class RateLimitedLoginView(LoginView):
    """Connexion protégée contre le bruteforce (par IP)."""
    template_name = "scoring/login.html"
    redirect_authenticated_user = True

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        if settings.DEMO_MODE and settings.DEMO_PASSWORD:
            ctx["demo_password"] = settings.DEMO_PASSWORD
            ctx["demo_accounts"] = [
                ("analyste", "Analyste crédit", "Saisit, score et décide les dossiers"),
                ("risk", "Risk manager", "Valide les dérogations (4 yeux), monitoring"),
                ("auditeur", "Auditeur", "Journal d'audit et monitoring, lecture seule"),
            ]
        return ctx


@login_required
def home(request):
    if request.user.has_perm("scoring.view_portfolio"):
        return redirect("dashboard")
    return redirect("application_list")


# --------------------------------------------------------------------------
# Tableau de bord
# --------------------------------------------------------------------------
PERIODS = {"7": 7, "30": 30, "90": 90, "365": 365}


@login_required
@perm("view_portfolio")
def dashboard(request):
    period_key = request.GET.get("period", "30")
    days = PERIODS.get(period_key, 30)
    since = timezone.now() - timedelta(days=days)
    qs = CreditApplication.objects.filter(created_at__gte=since)

    agg = qs.aggregate(
        total=Count("id"),
        approved=Count("id", filter=Q(status=Status.APPROVED)),
        rejected=Count("id", filter=Q(status=Status.REJECTED)),
        pending_decision=Count("id", filter=Q(status=Status.PENDING_DECISION)),
        pending_validation=Count("id", filter=Q(status=Status.PENDING_VALIDATION)),
        overrides=Count("id", filter=Q(is_override=True)),
        avg_pd=Avg("probability"),
        requested=Sum("amount"),
    )
    approved_qs = qs.filter(status=Status.APPROVED)
    approved_agg = approved_qs.aggregate(
        volume=Sum("amount"),
        el=Sum("expected_loss"),
        weighted_pd=Sum(ExpressionWrapper(F("probability") * F("amount"), output_field=FloatField())),
        avg_rate=Avg("interest_rate"),
    )
    decided = agg["approved"] + agg["rejected"]
    volume = approved_agg["volume"] or Decimal("0")
    el = approved_agg["el"] or Decimal("0")

    kpis = {
        **agg,
        "approval_rate": round(100 * agg["approved"] / decided, 1) if decided else None,
        "volume": volume,
        "expected_loss": el,
        "cost_of_risk": round(float(el) / float(volume) * 100, 2) if volume else None,
        "weighted_pd": round(100 * float(approved_agg["weighted_pd"] or 0) / float(volume), 2) if volume else None,
        "avg_pd": round(100 * (agg["avg_pd"] or 0), 2),
        "avg_rate": approved_agg["avg_rate"],
    }

    # Volumes quotidiens
    daily = {
        row["day"]: row
        for row in qs.annotate(day=TruncDate("created_at")).values("day").annotate(
            n=Count("id"), approved=Count("id", filter=Q(status=Status.APPROVED))
        )
    }
    today = timezone.localdate()
    chart_days = min(days, 30)
    volume_series = []
    for i in range(chart_days - 1, -1, -1):
        d = today - timedelta(days=i)
        row = daily.get(d, {})
        volume_series.append({"label": d.strftime("%d/%m"), "n": row.get("n", 0), "approved": row.get("approved", 0)})

    reco = {r["recommendation"]: r["n"] for r in qs.values("recommendation").annotate(n=Count("id"))}
    ratings = {r["rating"]: r["n"] for r in qs.values("rating").annotate(n=Count("id"))}
    by_purpose = list(
        approved_qs.values("purpose").annotate(volume=Sum("amount"), n=Count("id")).order_by("-volume")
    )
    purpose_labels = dict(CreditApplication._meta.get_field("purpose").choices)
    for row in by_purpose:
        row["label"] = purpose_labels.get(row["purpose"], row["purpose"])
        row["share"] = round(100 * float(row["volume"]) / float(volume), 1) if volume else 0

    charts = {
        "volume": volume_series,
        "recommendation": [
            {"label": "Favorable", "value": reco.get("ACCEPT", 0), "tone": "ok"},
            {"label": "Examen requis", "value": reco.get("REVIEW", 0), "tone": "warn"},
            {"label": "Défavorable", "value": reco.get("REJECT", 0), "tone": "bad"},
        ],
        "ratings": [{"label": str(g), "value": ratings.get(g, 0)} for g in range(1, 11)],
    }

    my_queue = None
    if request.user.has_perm("scoring.validate_application"):
        my_queue = ("validation", CreditApplication.objects.filter(status=Status.PENDING_VALIDATION)
                    .exclude(decided_by=request.user).count())
    elif request.user.has_perm("scoring.decide_application"):
        my_queue = ("decision", CreditApplication.objects.filter(status=Status.PENDING_DECISION).count())

    return render(request, "scoring/dashboard.html", {
        "kpis": kpis,
        "charts": charts,
        "by_purpose": by_purpose,
        "recent": qs.select_related("customer")[:8],
        "period": str(days),
        "periods": [("7", "7 jours"), ("30", "30 jours"), ("90", "90 jours"), ("365", "12 mois")],
        "my_queue": my_queue,
        "nav": "dashboard",
    })


# --------------------------------------------------------------------------
# Dossiers
# --------------------------------------------------------------------------
SORTS = {
    "date": "created_at", "-date": "-created_at",
    "amount": "amount", "-amount": "-amount",
    "pd": "probability", "-pd": "-probability",
    "ref": "reference", "-ref": "-reference",
}


def filtered_applications(request, base_qs=None):
    form = ApplicationFilterForm(request.GET or None)
    qs = (base_qs if base_qs is not None else CreditApplication.objects.all()).select_related("customer", "decided_by")
    if form.is_valid():
        d = form.cleaned_data
        if d.get("q"):
            q = d["q"].strip()
            qs = qs.filter(Q(reference__icontains=q) | Q(customer__reference__icontains=q)
                           | Q(customer__last_name__icontains=q) | Q(customer__first_name__icontains=q))
        if d.get("status"):
            qs = qs.filter(status=d["status"])
        if d.get("recommendation"):
            qs = qs.filter(recommendation=d["recommendation"])
        tz = timezone.get_current_timezone()
        if d.get("start"):
            qs = qs.filter(created_at__gte=datetime.combine(d["start"], time.min, tzinfo=tz))
        if d.get("end"):
            qs = qs.filter(created_at__lte=datetime.combine(d["end"], time.max, tzinfo=tz))
    sort = request.GET.get("sort", "-date")
    qs = qs.order_by(SORTS.get(sort, "-created_at"))
    return form, qs, sort


@login_required
@perm("view_creditapplication")
def application_list(request):
    form, qs, sort = filtered_applications(request)
    page = Paginator(qs, 20).get_page(request.GET.get("page"))
    params = request.GET.copy()
    params.pop("page", None)
    return render(request, "scoring/application_list.html", {
        "filter_form": form, "page_obj": page, "sort": sort, "querystring": params.urlencode(),
        "nav": "applications", "title": "Dossiers de crédit",
    })


@login_required
@perm("validate_application")
def validation_queue(request):
    base = CreditApplication.objects.filter(status=Status.PENDING_VALIDATION)
    form, qs, sort = filtered_applications(request, base)
    page = Paginator(qs, 20).get_page(request.GET.get("page"))
    return render(request, "scoring/application_list.html", {
        "filter_form": None, "page_obj": page, "sort": sort, "querystring": "",
        "nav": "validation", "title": "File de validation (4 yeux)",
        "subtitle": "Dérogations à la recommandation et dossiers hors délégation analyste.",
    })


@login_required
@perm("add_creditapplication")
def application_new(request):
    if request.method == "POST":
        form = CreditApplicationForm(request.POST)
        if form.is_valid():
            try:
                app = workflow.submit_application(form.cleaned_data, user=request.user, request=request)
            except FileNotFoundError:
                logger.exception("Modèle indisponible")
                messages.error(request, "Le moteur de scoring est indisponible. Contactez l'exploitation.")
            except Exception:
                logger.exception("Erreur pendant le scoring")
                messages.error(request, "Une erreur technique est survenue. Le dossier n'a pas été enregistré.")
            else:
                messages.success(request, f"Dossier {app.reference} créé et scoré.")
                return redirect("application_detail", reference=app.reference)
    else:
        form = CreditApplicationForm()
    return render(request, "scoring/application_form.html", {
        "form": form,
        "nav": "new",
        "policy": get_policy(),
        "model_ready": services.model_available(),
    })


@login_required
@perm("view_creditapplication")
def application_detail(request, reference):
    app = get_object_or_404(CreditApplication.objects.select_related(
        "customer", "decided_by", "validated_by", "created_by"), reference=reference)
    log_event(AuditEvent.Action.APPLICATION_VIEWED, request=request, object_ref=app.reference)

    schedule = finance.amortization_schedule(app.amount, app.interest_rate, app.duration_months)
    yearly = []
    for year_idx in range(0, len(schedule), 12):
        chunk = schedule[year_idx:year_idx + 12]
        yearly.append({
            "year": year_idx // 12 + 1,
            "interest": sum(line.interest for line in chunk),
            "principal": sum(line.principal for line in chunk),
            "remaining": chunk[-1].remaining,
        })
    total_interest = sum(line.interest for line in schedule)

    shap = app.explanation or {}
    max_impact = max([abs(x["impact"]) for x in shap.get("risk_up", []) + shap.get("risk_down", [])] or [1])

    user = request.user
    can_decide = user.has_perm("scoring.decide_application") and app.status == Status.PENDING_DECISION
    can_validate = (user.has_perm("scoring.validate_application") and app.status == Status.PENDING_VALIDATION
                    and app.decided_by_id != user.pk)
    four_eyes_blocked = (user.has_perm("scoring.validate_application") and app.status == Status.PENDING_VALIDATION
                         and app.decided_by_id == user.pk)

    thresholds = services.policy
    return render(request, "scoring/application_detail.html", {
        "app": app,
        "yearly": yearly,
        "total_interest": total_interest,
        "total_cost": app.amount + total_interest,
        "shap": shap,
        "max_impact": max_impact,
        "can_decide": can_decide,
        "can_validate": can_validate,
        "four_eyes_blocked": four_eyes_blocked,
        "decision_form": DecisionForm(),
        "events": AuditEvent.objects.filter(object_ref=app.reference).exclude(
            action=AuditEvent.Action.APPLICATION_VIEWED).order_by("id"),
        "thresholds": {"accept": thresholds["t_accept"] * 100, "reject": thresholds["t_reject"] * 100},
        "gauge_pct": min(app.probability / 0.5, 1) * 100,
        "nav": "applications",
    })


def _transition(request, reference, fn):
    app = get_object_or_404(CreditApplication, reference=reference)
    form = DecisionForm(request.POST)
    if not form.is_valid():
        messages.error(request, "Merci de choisir une décision.")
        return redirect("application_detail", reference=reference)
    try:
        app = fn(app, user=request.user, decision=form.cleaned_data["decision"],
                 comment=form.cleaned_data["comment"], request=request)
    except PermissionDenied as e:
        messages.error(request, str(e))
    except ValidationError as e:
        messages.error(request, " ".join(e.messages))
    else:
        messages.success(request, f"Dossier {app.reference} : {app.get_status_display().lower()}.")
    return redirect("application_detail", reference=reference)


@login_required
@require_POST
def application_decide(request, reference):
    return _transition(request, reference, workflow.decide)


@login_required
@require_POST
def application_validate(request, reference):
    return _transition(request, reference, workflow.validate)


@login_required
@perm("view_creditapplication")
def application_report(request, reference):
    app = get_object_or_404(CreditApplication.objects.select_related("customer", "decided_by", "validated_by"),
                            reference=reference)
    events = list(AuditEvent.objects.filter(object_ref=app.reference).exclude(
        action=AuditEvent.Action.APPLICATION_VIEWED).order_by("id"))
    pdf = application_pdf(app, events)
    log_event(AuditEvent.Action.EXPORT, request=request, object_ref=app.reference, details={"format": "pdf"})
    response = HttpResponse(pdf, content_type="application/pdf")
    response["Content-Disposition"] = f'attachment; filename="fiche-decision-{app.reference}.pdf"'
    return response


@login_required
@perm("view_portfolio")
def export_csv(request):
    _, qs, _ = filtered_applications(request)
    response = HttpResponse(content_type="text/csv; charset=utf-8")
    response["Content-Disposition"] = f'attachment; filename="dossiers-{timezone.localdate():%Y%m%d}.csv"'
    response.write("﻿")
    writer = csv.writer(response, delimiter=";")
    writer.writerow(["Référence", "Date", "N° client", "Montant", "Durée (mois)", "Taux", "Mensualité",
                     "Taux d'effort", "PD (%)", "Note", "Recommandation", "Statut", "Dérogation",
                     "Décideur", "Validateur", "Perte attendue", "Version modèle"])
    count = 0
    for a in qs.select_related("validated_by").iterator():
        count += 1
        writer.writerow([
            a.reference, timezone.localtime(a.created_at).strftime("%d/%m/%Y %H:%M"), a.customer.reference,
            a.amount, a.duration_months, a.interest_rate, a.monthly_payment, a.debt_to_income,
            f"{a.probability_pct:.2f}", a.rating, a.get_recommendation_display(), a.get_status_display(),
            "Oui" if a.is_override else "Non", a.decided_by.get_username() if a.decided_by else "",
            a.validated_by.get_username() if a.validated_by else "", a.expected_loss, a.model_version,
        ])
    log_event(AuditEvent.Action.EXPORT, request=request, details={"format": "csv", "rows": count,
                                                                   "filters": request.GET.dict()})
    return response


# --------------------------------------------------------------------------
# Monitoring & audit
# --------------------------------------------------------------------------
@login_required
@perm("view_monitoring")
def monitoring_view(request):
    days = PERIODS.get(request.GET.get("period", "90"), 90)
    return render(request, "scoring/monitoring.html", {
        "drift": monitoring.compute_drift(days),
        "stats": monitoring.decision_stats(days),
        "meta": services.get_model_metadata(),
        "policy": services.policy,
        "credit_policy": get_policy(),
        "period": str(days),
        "periods": [("30", "30 jours"), ("90", "90 jours"), ("365", "12 mois")],
        "nav": "monitoring",
    })


@login_required
@perm("view_auditevent_log")
def audit_log(request):
    qs = AuditEvent.objects.all()
    action = request.GET.get("action", "")
    q = request.GET.get("q", "").strip()
    if action:
        qs = qs.filter(action=action)
    if q:
        qs = qs.filter(Q(actor_label__icontains=q) | Q(object_ref__icontains=q))
    page = Paginator(qs, 30).get_page(request.GET.get("page"))
    intact, checked, broken = verify_chain()
    params = request.GET.copy()
    params.pop("page", None)
    return render(request, "scoring/audit_log.html", {
        "page_obj": page, "actions": AuditEvent.Action.choices, "action": action, "q": q,
        "chain_ok": intact, "chain_checked": checked, "chain_broken": broken,
        "querystring": params.urlencode(), "nav": "audit",
    })


# --------------------------------------------------------------------------
# Supervision
# --------------------------------------------------------------------------
def healthz(request):
    """Sonde de supervision (load balancer / Docker). Aucune donnée sensible."""
    db_ok = True
    try:
        connection.ensure_connection()
    except Exception:
        db_ok = False
    model_ok = services.model_available()
    ok = db_ok and model_ok
    return JsonResponse({
        "status": "ok" if ok else "degraded",
        "database": db_ok,
        "model_loaded": model_ok,
        "shap_loaded": services.shap_available(),
        "model_version": services.get_model_version() if model_ok else None,
    }, status=200 if ok else 503)


def permission_denied(request, exception=None):
    return render(request, "scoring/error.html", {
        "code": 403, "title": "Accès refusé",
        "message": "Votre profil n'est pas habilité à accéder à cette page.",
    }, status=403)


def page_not_found(request, exception=None):
    return render(request, "scoring/error.html", {
        "code": 404, "title": "Page introuvable", "message": "La ressource demandée n'existe pas.",
    }, status=404)
