"""Écriture et vérification du journal d'audit chaîné."""
from __future__ import annotations

import logging

from django.conf import settings

from .models import AuditEvent

audit_logger = logging.getLogger("scoring.audit")


def get_client_ip(request) -> str | None:
    if request is None or settings.DEMO_MODE:
        # En démo publique, les IP des visiteurs ne sont pas conservées (RGPD) :
        # le journal d'audit y est consultable par tous.
        return None
    # Derrière un reverse proxy de confiance (Render, nginx), la vraie IP
    # cliente est la première de X-Forwarded-For.
    forwarded_for = request.META.get("HTTP_X_FORWARDED_FOR")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    return request.META.get("REMOTE_ADDR")


def log_event(action: str, *, request=None, user=None, actor_label: str | None = None,
              object_ref: str = "", details: dict | None = None) -> AuditEvent:
    if user is None and request is not None and getattr(request, "user", None) is not None:
        if request.user.is_authenticated:
            user = request.user
    label = actor_label or (user.get_username() if user is not None else "système")
    event = AuditEvent.objects.create(
        actor=user,
        actor_label=label,
        action=action,
        object_ref=object_ref,
        details=details or {},
        ip=get_client_ip(request),
    )
    audit_logger.info("audit action=%s actor=%s object=%s details=%s", action, label, object_ref, details or {})
    return event


def verify_chain() -> tuple[bool, int, AuditEvent | None]:
    """Parcourt la chaîne dans l'ordre. Retourne (intègre, nb vérifiés, 1er événement corrompu)."""
    prev = AuditEvent.GENESIS
    count = 0
    for event in AuditEvent.objects.order_by("id").iterator():
        if event.prev_hash != prev or event.compute_hash() != event.hash:
            return False, count, event
        prev = event.hash
        count += 1
    return True, count, None
