from django.apps import AppConfig
from django.db.models.signals import post_migrate


def _create_roles(sender, verbosity=0, **kwargs):
    from .roles import ensure_roles

    ensure_roles(verbosity=0)


class ScoringConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "scoring"
    verbose_name = "Scoring crédit"

    def ready(self):
        from . import signals  # noqa: F401  (connexion des signaux d'audit)

        post_migrate.connect(_create_roles, sender=self)
