"""Journalisation des événements d'authentification."""
from django.contrib.auth.signals import user_logged_in, user_logged_out, user_login_failed
from django.dispatch import receiver

from .audit import log_event
from .models import AuditEvent


@receiver(user_logged_in)
def on_login(sender, request, user, **kwargs):
    log_event(AuditEvent.Action.LOGIN, request=request, user=user)


@receiver(user_logged_out)
def on_logout(sender, request, user, **kwargs):
    if user is not None:
        log_event(AuditEvent.Action.LOGOUT, request=request, user=user)


@receiver(user_login_failed)
def on_login_failed(sender, credentials, request=None, **kwargs):
    # On ne journalise jamais le mot de passe, seulement l'identifiant tenté.
    log_event(
        AuditEvent.Action.LOGIN_FAILED,
        request=request,
        actor_label="anonyme",
        details={"username": str(credentials.get("username", ""))[:150]},
    )
