"""Filtres d'affichage au format bancaire français."""
from decimal import Decimal, InvalidOperation

from django import template

from ..roles import user_roles

register = template.Library()

NBSP = " "  # espace fine insécable (séparateur de milliers)


def _num(value, decimals):
    try:
        v = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return "—"
    s = f"{v:,.{decimals}f}"
    return s.replace(",", NBSP).replace(".", ",")


@register.filter
def eur(value, decimals=0):
    if value is None or value == "":
        return "—"
    return f"{_num(value, int(decimals))} €"


@register.filter
def num(value, decimals=0):
    if value is None or value == "":
        return "—"
    return _num(value, int(decimals))


@register.filter
def pct(value, decimals=1):
    if value is None or value == "":
        return "—"
    return f"{_num(value, int(decimals))} %"


@register.filter
def times(value, factor):
    try:
        return float(value) * float(factor)
    except (TypeError, ValueError):
        return 0


@register.filter
def bar_width(value, maximum):
    try:
        return round(min(abs(float(value)) / float(maximum), 1) * 100, 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0


TONE = {
    "ACCEPT": "ok", "REVIEW": "warn", "REJECT": "bad",
    "APPROVED": "ok", "REJECTED": "bad", "PENDING_DECISION": "info", "PENDING_VALIDATION": "warn",
    "INFO": "info", "stable": "ok", "watch": "warn", "drift": "bad",
}


@register.filter
def tone(code):
    return TONE.get(str(code), "neutral")


@register.filter
def rating_tone(rating):
    try:
        r = int(rating)
    except (TypeError, ValueError):
        return "neutral"
    return "ok" if r <= 5 else "warn" if r <= 8 else "bad"


@register.simple_tag
def roles_of(user):
    return ", ".join(user_roles(user)) or "Aucun rôle"


@register.simple_tag(takes_context=True)
def sort_link(context, key):
    current = context.get("sort", "")
    return f"-{key}" if current == key else key
