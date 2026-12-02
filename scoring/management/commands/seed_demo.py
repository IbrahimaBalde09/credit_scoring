"""
Jeu de données de démonstration : utilisateurs par rôle et dossiers réalistes
couvrant tout le workflow (décisions, dérogations, validations 4 yeux).

Réservé aux environnements hors production : refuse de s'exécuter si
DEBUG=False, sauf --force.
"""
import os
import random
import secrets
from datetime import timedelta

from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management.base import BaseCommand, CommandError
from django.utils import timezone

from scoring import roles, workflow
from scoring.models import CreditApplication

FIRST = ["Camille", "Lucas", "Léa", "Hugo", "Chloé", "Nathan", "Manon", "Louis", "Inès", "Adam",
         "Sarah", "Yanis", "Emma", "Mamadou", "Aïcha", "Thomas", "Julie", "Karim", "Fatou", "Paul"]
LAST = ["Martin", "Bernard", "Diallo", "Petit", "Durand", "Leroy", "Moreau", "Simon", "Laurent", "Barry",
        "Michel", "Garcia", "David", "Bertrand", "Roux", "Vincent", "Fournier", "Morel", "Camara", "Girard"]
USERS = [
    ("analyste", "Claire", "Dumont", roles.ANALYST),
    ("analyste2", "Mehdi", "Benali", roles.ANALYST),
    ("risk", "Sophie", "Lefèvre", roles.RISK_MANAGER),
    ("risk2", "Ibrahim", "Sow", roles.RISK_MANAGER),
    ("auditeur", "Marc", "Renaud", roles.AUDITOR),
]
REJECT_REASONS = [
    "Taux d'effort et reste à vivre incompatibles avec la charge de remboursement.",
    "Profil de risque trop élevé au regard de la politique d'octroi.",
    "Instabilité professionnelle et historique de crédit insuffisant.",
]


def random_profile(rng: random.Random, idx: int) -> dict:
    age = rng.randint(21, 62)
    grade = rng.choices("ABCDEFG", weights=[30, 30, 20, 11, 5, 3, 1])[0]
    income = round(rng.lognormvariate(10.75, 0.45), -2)
    amount = max(round(min(rng.lognormvariate(9.0, 0.65), 40000), -2), 1000)
    base_rate = {"A": 6.5, "B": 9.5, "C": 12.5, "D": 14.5, "E": 16.5, "F": 18.5, "G": 20.5}[grade]
    return {
        "customer_reference": f"CLT-{100000 + idx}",
        "first_name": rng.choice(FIRST),
        "last_name": rng.choice(LAST),
        "email": "",
        "age": age,
        "annual_income": income,
        "monthly_charges": rng.choice([0, 0, 0, 120, 250, 400, 650, 900]),
        "home_ownership": rng.choices(["RENT", "MORTGAGE", "OWN", "OTHER"], weights=[50, 40, 8, 2])[0],
        "employment_length": min(rng.randint(0, 15), age - 18),
        "credit_history_length": min(rng.randint(2, 15), max(age - 19, 2)),
        "prior_default": rng.random() < 0.15,
        "amount": amount,
        "duration_months": rng.choice([12, 24, 36, 36, 48, 60, 72]),
        "interest_rate": round(base_rate + rng.uniform(-1.2, 1.2), 2),
        "purpose": rng.choice(["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]),
        "loan_grade": grade,
    }


class Command(BaseCommand):
    help = "Crée des utilisateurs de démonstration et des dossiers de crédit (hors production)."

    def add_arguments(self, parser):
        parser.add_argument("--applications", type=int, default=120)
        parser.add_argument("--days", type=int, default=75)
        parser.add_argument("--seed", type=int, default=7)
        parser.add_argument("--password", default="",
                            help="Mot de passe commun (sinon variable DEMO_PASSWORD, sinon généré).")
        parser.add_argument("--force", action="store_true")
        parser.add_argument("--if-empty", action="store_true",
                            help="Ne crée les dossiers que si la base n'en contient aucun (démarrage idempotent).")

    def handle(self, *args, **opts):
        if not settings.DEBUG and not opts["force"]:
            raise CommandError("Commande de démonstration refusée hors DEBUG (utiliser --force en recette).")

        roles.ensure_roles()
        # Le mot de passe peut venir de l'environnement pour ne pas apparaître
        # dans la ligne de commande (visible dans la liste des processus).
        opts["password"] = opts["password"] or os.environ.get("DEMO_PASSWORD", "")
        password = opts["password"] or secrets.token_urlsafe(12)
        User = get_user_model()
        users = {}
        for username, first, last, role in USERS:
            user, created = User.objects.get_or_create(username=username,
                                                       defaults={"first_name": first, "last_name": last})
            if created or opts["password"]:
                user.set_password(password)
                user.save()
            user.groups.set([Group.objects.get(name=role)])
            users[username] = User.objects.get(pk=user.pk)  # recharge le cache de permissions

        rng = random.Random(opts["seed"])
        analysts = [users["analyste"], users["analyste2"]]
        risk = [users["risk"], users["risk2"]]
        now = timezone.now()
        start_idx = CreditApplication.objects.count()
        n = opts["applications"]
        if opts["if_empty"] and start_idx:
            n = 0
        for i in range(n):
            analyst = rng.choice(analysts)
            app = workflow.submit_application(random_profile(rng, start_idx + i), user=analyst)
            created_at = now - timedelta(days=opts["days"] * (1 - i / n), hours=rng.uniform(0, 8))
            CreditApplication.objects.filter(pk=app.pk).update(created_at=created_at)

            if i > n * 0.9:  # les dossiers les plus récents restent en attente
                continue
            reco = app.recommendation
            if reco == "ACCEPT":
                decision = "REJECTED" if rng.random() < 0.04 else "APPROVED"
            elif reco == "REJECT":
                decision = "APPROVED" if rng.random() < 0.06 else "REJECTED"
            else:
                decision = "APPROVED" if rng.random() < 0.55 else "REJECTED"
            comment = rng.choice(REJECT_REASONS) if decision == "REJECTED" else ""
            if workflow.is_override(reco, decision):
                comment = ("Dérogation : caution solidaire apportée et relation client de longue date."
                           if decision == "APPROVED"
                           else "Dérogation : incohérences relevées dans les justificatifs de revenus.")
            app = workflow.decide(app, user=analyst, decision=decision, comment=comment)

            if app.status == CreditApplication.Status.PENDING_VALIDATION and rng.random() < 0.8:
                confirm = rng.random() < 0.85
                final = app.proposed_decision if confirm else (
                    "REJECTED" if app.proposed_decision == "APPROVED" else "APPROVED")
                workflow.validate(app, user=rng.choice(risk), decision=final,
                                  comment="" if confirm else "Proposition infirmée après revue complète du dossier.")

        self.stdout.write(self.style.SUCCESS(f"{n} dossiers créés ({start_idx} déjà présents)."))
        self.stdout.write("Comptes de démonstration : " + ", ".join(u[0] for u in USERS))
        if not opts["password"]:
            self.stdout.write(f"Mot de passe généré (commun aux comptes créés) : {password}")
