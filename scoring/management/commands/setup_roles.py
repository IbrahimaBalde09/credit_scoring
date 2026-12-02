from django.core.management.base import BaseCommand

from scoring.roles import ensure_roles


class Command(BaseCommand):
    help = "Crée / met à jour les rôles (groupes) et leurs permissions."

    def handle(self, *args, **options):
        ensure_roles(verbosity=1)
        self.stdout.write(self.style.SUCCESS("Rôles à jour."))
