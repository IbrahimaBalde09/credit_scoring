import hashlib
import json

from django.conf import settings
from django.core.exceptions import PermissionDenied
from django.db import models, transaction
from django.utils import timezone

HOME_OWNERSHIP_CHOICES = [
    ("RENT", "Locataire"),
    ("OWN", "Propriétaire"),
    ("MORTGAGE", "Propriétaire (crédit immobilier en cours)"),
    ("OTHER", "Autre"),
]

PURPOSE_CHOICES = [
    ("PERSONAL", "Prêt personnel"),
    ("EDUCATION", "Études"),
    ("MEDICAL", "Frais médicaux"),
    ("VENTURE", "Création d'entreprise"),
    ("HOMEIMPROVEMENT", "Travaux"),
    ("DEBTCONSOLIDATION", "Regroupement de crédits"),
]

GRADE_CHOICES = [(g, g) for g in "ABCDEFG"]

RECOMMENDATION_CHOICES = [
    ("ACCEPT", "Favorable"),
    ("REVIEW", "Examen requis"),
    ("REJECT", "Défavorable"),
]


class Customer(models.Model):
    reference = models.CharField("Numéro client", max_length=50, unique=True)
    last_name = models.CharField("Nom", max_length=100, blank=True)
    first_name = models.CharField("Prénom", max_length=100, blank=True)
    email = models.EmailField("E-mail", blank=True)
    created_at = models.DateTimeField("Créé le", auto_now_add=True)

    class Meta:
        verbose_name = "Client"
        verbose_name_plural = "Clients"
        ordering = ["reference"]

    def __str__(self):
        return f"{self.reference} {self.display_name}".strip()

    @property
    def display_name(self) -> str:
        return " ".join(p for p in [self.first_name, self.last_name.upper()] if p)


class CreditApplication(models.Model):
    class Status(models.TextChoices):
        PENDING_DECISION = "PENDING_DECISION", "En attente de décision"
        PENDING_VALIDATION = "PENDING_VALIDATION", "En attente de validation"
        APPROVED = "APPROVED", "Accordé"
        REJECTED = "REJECTED", "Refusé"

    class Source(models.TextChoices):
        WEB = "WEB", "Agence (saisie analyste)"
        API = "API", "API SI"
        LEGACY = "LEGACY", "Reprise historique v1"

    FINAL_STATUSES = (Status.APPROVED, Status.REJECTED)

    reference = models.CharField("Référence dossier", max_length=30, unique=True, editable=False)
    customer = models.ForeignKey(Customer, verbose_name="Client", related_name="applications", on_delete=models.PROTECT)

    # --- Situation de l'emprunteur (photographie à la date de la demande) ---
    age = models.PositiveSmallIntegerField("Âge")
    annual_income = models.DecimalField("Revenu annuel net (€)", max_digits=12, decimal_places=2)
    monthly_charges = models.DecimalField("Charges de crédit existantes (€/mois)", max_digits=10, decimal_places=2, default=0)
    home_ownership = models.CharField("Logement", max_length=20, choices=HOME_OWNERSHIP_CHOICES)
    employment_length = models.PositiveSmallIntegerField("Ancienneté professionnelle (ans)")
    credit_history_length = models.PositiveSmallIntegerField("Ancienneté historique de crédit (ans)")
    prior_default = models.BooleanField("Incident de paiement antérieur", default=False)

    # --- Caractéristiques du prêt ---
    amount = models.DecimalField("Montant demandé (€)", max_digits=12, decimal_places=2)
    duration_months = models.PositiveSmallIntegerField("Durée (mois)")
    interest_rate = models.DecimalField("Taux nominal annuel (%)", max_digits=5, decimal_places=2)
    purpose = models.CharField("Objet du prêt", max_length=30, choices=PURPOSE_CHOICES)
    loan_grade = models.CharField("Cotation crédit", max_length=1, choices=GRADE_CHOICES)

    # --- Résultat du moteur de scoring ---
    probability = models.FloatField("Probabilité de défaut (PD)")
    rating = models.PositiveSmallIntegerField("Note interne (1-10)")
    model_recommendation = models.CharField("Recommandation du modèle", max_length=10, choices=RECOMMENDATION_CHOICES)
    recommendation = models.CharField("Recommandation finale", max_length=10, choices=RECOMMENDATION_CHOICES, db_index=True)
    rule_results = models.JSONField("Règles de politique déclenchées", default=list)
    explanation = models.JSONField("Explicabilité (SHAP)", default=dict)
    monthly_payment = models.DecimalField("Mensualité (€)", max_digits=10, decimal_places=2)
    debt_to_income = models.DecimalField("Taux d'effort après crédit (%)", max_digits=6, decimal_places=2)
    remaining_income = models.DecimalField("Reste à vivre (€/mois)", max_digits=12, decimal_places=2)
    expected_loss = models.DecimalField("Perte attendue (€)", max_digits=12, decimal_places=2)
    model_version = models.CharField("Version du modèle", max_length=100)

    # --- Workflow de décision ---
    status = models.CharField("Statut", max_length=20, choices=Status.choices, default=Status.PENDING_DECISION, db_index=True)
    proposed_decision = models.CharField("Décision proposée", max_length=10, blank=True,
                                         choices=[("APPROVED", "Accord"), ("REJECTED", "Refus")])
    decision_comment = models.TextField("Motivation de la décision", blank=True)
    decided_by = models.ForeignKey(settings.AUTH_USER_MODEL, verbose_name="Décision par", null=True, blank=True,
                                   related_name="decided_applications", on_delete=models.PROTECT)
    decided_at = models.DateTimeField("Date de décision", null=True, blank=True)
    is_override = models.BooleanField("Dérogation à la recommandation", default=False)
    validation_comment = models.TextField("Commentaire de validation", blank=True)
    validated_by = models.ForeignKey(settings.AUTH_USER_MODEL, verbose_name="Validé par", null=True, blank=True,
                                     related_name="validated_applications", on_delete=models.PROTECT)
    validated_at = models.DateTimeField("Date de validation", null=True, blank=True)

    # --- Traçabilité ---
    source = models.CharField("Canal", max_length=10, choices=Source.choices, default=Source.WEB)
    request_ip = models.GenericIPAddressField("Adresse IP", null=True, blank=True)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, verbose_name="Saisi par", null=True, blank=True,
                                   related_name="created_applications", on_delete=models.PROTECT)
    created_at = models.DateTimeField("Date de la demande", default=timezone.now, db_index=True)
    updated_at = models.DateTimeField("Dernière mise à jour", auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Dossier de crédit"
        verbose_name_plural = "Dossiers de crédit"
        permissions = [
            ("decide_application", "Peut statuer sur un dossier de crédit"),
            ("validate_application", "Peut valider un dossier (contrôle des 4 yeux)"),
            ("view_portfolio", "Peut consulter le pilotage du portefeuille"),
            ("view_monitoring", "Peut consulter le monitoring du modèle"),
            ("view_auditevent_log", "Peut consulter le journal d'audit"),
        ]

    def __str__(self):
        return self.reference

    def save(self, *args, **kwargs):
        if not self.reference:
            with transaction.atomic():
                year = timezone.now().year
                prefix = f"DOS-{year}-"
                last = (
                    CreditApplication.objects.filter(reference__startswith=prefix)
                    .order_by("-reference").values_list("reference", flat=True).first()
                )
                seq = int(last.rsplit("-", 1)[1]) + 1 if last else 1
                self.reference = f"{prefix}{seq:06d}"
                super().save(*args, **kwargs)
                return
        super().save(*args, **kwargs)

    @property
    def probability_pct(self) -> float:
        return round(self.probability * 100, 2)

    @property
    def is_final(self) -> bool:
        return self.status in self.FINAL_STATUSES

    @property
    def blocking_rules(self) -> list:
        return [r for r in self.rule_results if r.get("severity") in ("REVIEW", "REJECT")]


class AuditEvent(models.Model):
    """
    Journal d'audit en ajout seul, chaîné par empreintes SHA-256.

    Chaque événement contient le hash du précédent : toute modification ou
    suppression a posteriori d'une ligne (même directement en base) casse la
    chaîne et est détectée par `python manage.py verify_audit_chain`.
    """

    class Action(models.TextChoices):
        LOGIN = "LOGIN", "Connexion"
        LOGIN_FAILED = "LOGIN_FAILED", "Échec de connexion"
        LOGOUT = "LOGOUT", "Déconnexion"
        APPLICATION_CREATED = "APP_CREATED", "Dossier créé et scoré"
        DECISION_PROPOSED = "DECISION", "Décision analyste"
        VALIDATION = "VALIDATION", "Validation risk manager"
        APPLICATION_VIEWED = "APP_VIEWED", "Consultation d'un dossier"
        EXPORT = "EXPORT", "Export de données"
        API_REJECTED = "API_REJECTED", "Appel API refusé"

    timestamp = models.DateTimeField("Horodatage", default=timezone.now, db_index=True)
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, verbose_name="Utilisateur", null=True, blank=True,
                              on_delete=models.SET_NULL, related_name="audit_events")
    actor_label = models.CharField("Acteur", max_length=150)
    action = models.CharField("Action", max_length=20, choices=Action.choices, db_index=True)
    object_ref = models.CharField("Objet", max_length=50, blank=True, db_index=True)
    details = models.JSONField("Détails", default=dict)
    ip = models.GenericIPAddressField("Adresse IP", null=True, blank=True)
    prev_hash = models.CharField(max_length=64)
    hash = models.CharField(max_length=64, unique=True)

    class Meta:
        ordering = ["-id"]
        verbose_name = "Événement d'audit"
        verbose_name_plural = "Journal d'audit"

    GENESIS = "0" * 64

    def compute_hash(self) -> str:
        payload = json.dumps(
            {
                "timestamp": self.timestamp.isoformat(),
                "actor": self.actor_label,
                "action": self.action,
                "object_ref": self.object_ref,
                "details": self.details,
                "ip": self.ip,
                "prev_hash": self.prev_hash,
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def save(self, *args, **kwargs):
        if self.pk is not None:
            raise PermissionDenied("Le journal d'audit est en ajout seul : modification interdite.")
        with transaction.atomic():
            last = AuditEvent.objects.select_for_update().order_by("-id").first()
            self.prev_hash = last.hash if last else self.GENESIS
            self.hash = self.compute_hash()
            super().save(*args, **kwargs)

    def delete(self, *args, **kwargs):
        raise PermissionDenied("Le journal d'audit est en ajout seul : suppression interdite.")
