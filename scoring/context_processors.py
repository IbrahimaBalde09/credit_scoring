from django.conf import settings

from .models import CreditApplication


def navigation(request):
    user = getattr(request, "user", None)
    if user is None or not user.is_authenticated:
        return {}
    ctx = {
        "session_ttl": settings.SESSION_COOKIE_AGE,
        "environment": getattr(settings, "ENVIRONMENT_LABEL", ""),
    }
    if user.has_perm("scoring.validate_application"):
        ctx["nav_validation_count"] = (
            CreditApplication.objects.filter(status=CreditApplication.Status.PENDING_VALIDATION)
            .exclude(decided_by=user).count()
        )
    if user.has_perm("scoring.decide_application"):
        ctx["nav_decision_count"] = CreditApplication.objects.filter(
            status=CreditApplication.Status.PENDING_DECISION).count()
    return ctx
