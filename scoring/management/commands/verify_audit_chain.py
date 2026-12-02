from django.core.management.base import BaseCommand, CommandError

from scoring.audit import verify_chain


class Command(BaseCommand):
    help = "Vérifie l'intégrité du journal d'audit chaîné (à planifier quotidiennement)."

    def handle(self, *args, **options):
        ok, count, broken = verify_chain()
        if not ok:
            raise CommandError(
                f"Rupture d'intégrité à l'événement #{broken.id} ({broken.timestamp:%Y-%m-%d %H:%M:%S}) "
                f"après {count} événement(s) valides."
            )
        self.stdout.write(self.style.SUCCESS(f"Journal d'audit intègre : {count} événement(s) vérifié(s)."))
