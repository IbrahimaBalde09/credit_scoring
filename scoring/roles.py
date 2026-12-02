"""
Habilitations (RBAC) : séparation des fonctions entre les métiers.

- Analyste crédit : instruit les demandes et statue dans sa délégation.
- Risk manager    : valide les dérogations et dossiers hors délégation
                    (contrôle des 4 yeux), pilote le portefeuille et le modèle.
- Auditeur        : accès en lecture seule, y compris au journal d'audit ;
                    ne peut ni créer ni décider.
"""
from __future__ import annotations

ANALYST = "Analyste crédit"
RISK_MANAGER = "Risk manager"
AUDITOR = "Auditeur"

ROLE_PERMISSIONS = {
    ANALYST: [
        "add_creditapplication",
        "view_creditapplication",
        "view_customer",
        "decide_application",
        "view_portfolio",
    ],
    RISK_MANAGER: [
        "view_creditapplication",
        "view_customer",
        "validate_application",
        "view_portfolio",
        "view_monitoring",
    ],
    AUDITOR: [
        "view_creditapplication",
        "view_customer",
        "view_portfolio",
        "view_monitoring",
        "view_auditevent_log",
        "view_auditevent",
    ],
}


def ensure_roles(verbosity: int = 0) -> None:
    from django.contrib.auth.models import Group, Permission

    for role, codenames in ROLE_PERMISSIONS.items():
        group, _ = Group.objects.get_or_create(name=role)
        perms = Permission.objects.filter(content_type__app_label="scoring", codename__in=codenames)
        group.permissions.set(perms)
        if verbosity:
            print(f"Rôle « {role} » : {perms.count()} permission(s).")


def user_roles(user) -> list[str]:
    if not user.is_authenticated:
        return []
    if user.is_superuser:
        return ["Administrateur"]
    return list(user.groups.values_list("name", flat=True))
