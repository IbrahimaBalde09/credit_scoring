import re

from django import forms

from .models import GRADE_CHOICES, HOME_OWNERSHIP_CHOICES, PURPOSE_CHOICES, CreditApplication

# Âge minimal légal de travail : sert au contrôle de cohérence âge / ancienneté.
MIN_WORKING_AGE = 16
CUSTOMER_REF_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-_]{2,49}$")
DURATION_CHOICES = [(m, f"{m} mois ({m // 12} an{'s' if m >= 24 else ''})") for m in (12, 24, 36, 48, 60, 72, 84)]


class CreditApplicationForm(forms.Form):
    """Saisie d'une demande de crédit (agence ou API)."""

    # --- Identification ---
    customer_reference = forms.CharField(label="Numéro client", max_length=50,
                                         widget=forms.TextInput(attrs={"placeholder": "CLT-000123", "autocomplete": "off"}))
    last_name = forms.CharField(label="Nom", max_length=100, required=False)
    first_name = forms.CharField(label="Prénom", max_length=100, required=False)
    email = forms.EmailField(label="E-mail", required=False)

    # --- Situation ---
    age = forms.IntegerField(label="Âge", min_value=18, max_value=99)
    annual_income = forms.DecimalField(label="Revenu annuel net (€)", min_value=1000, max_value=10_000_000,
                                       decimal_places=2)
    monthly_charges = forms.DecimalField(label="Charges de crédit en cours (€/mois)", min_value=0, max_value=1_000_000,
                                         decimal_places=2, initial=0,
                                         help_text="Mensualités des crédits déjà en cours (immobilier, conso, LOA…).")
    home_ownership = forms.ChoiceField(label="Logement", choices=HOME_OWNERSHIP_CHOICES)
    employment_length = forms.IntegerField(label="Ancienneté professionnelle (ans)", min_value=0, max_value=60)
    credit_history_length = forms.IntegerField(label="Ancienneté historique de crédit (ans)", min_value=0, max_value=60)
    prior_default = forms.TypedChoiceField(label="Incident de paiement antérieur",
                                           choices=[("0", "Non"), ("1", "Oui")],
                                           coerce=lambda v: str(v).lower() in {"1", "true", "oui", "y", "yes"})

    # --- Prêt ---
    amount = forms.DecimalField(label="Montant demandé (€)", min_value=500, max_value=1_000_000, decimal_places=2)
    duration_months = forms.TypedChoiceField(label="Durée", choices=DURATION_CHOICES, coerce=int, initial=36)
    interest_rate = forms.DecimalField(label="Taux nominal annuel (%)", min_value=0, max_value=25, decimal_places=2,
                                       help_text="Plafonné sous le taux d'usure.")
    purpose = forms.ChoiceField(label="Objet du prêt", choices=PURPOSE_CHOICES)
    loan_grade = forms.ChoiceField(label="Cotation crédit", choices=GRADE_CHOICES,
                                   help_text="Cotation de l'emprunteur (A = meilleure, G = plus risquée).")

    consent = forms.BooleanField(
        label="Le client a été informé du traitement de ses données et de l'utilisation d'un outil "
              "d'aide à la décision (RGPD art. 13 et 22).",
        required=True,
    )

    def clean_customer_reference(self):
        ref = self.cleaned_data["customer_reference"].strip().upper()
        if not CUSTOMER_REF_RE.match(ref):
            raise forms.ValidationError("Format attendu : lettres, chiffres, tirets (3 à 50 caractères).")
        return ref

    def clean(self):
        cleaned = super().clean()
        age = cleaned.get("age")
        emp = cleaned.get("employment_length")
        hist = cleaned.get("credit_history_length")
        if age is not None:
            if emp is not None and emp > age - MIN_WORKING_AGE:
                self.add_error("employment_length",
                               f"Incohérent avec l'âge ({age} ans) : au plus {age - MIN_WORKING_AGE} ans.")
            if hist is not None and hist > age - 18 + 2:
                self.add_error("credit_history_length",
                               f"Incohérent avec l'âge ({age} ans) : historique de crédit trop long.")
        income = cleaned.get("annual_income")
        charges = cleaned.get("monthly_charges")
        if income is not None and charges is not None and charges * 12 > income:
            self.add_error("monthly_charges", "Les charges de crédit déclarées dépassent le revenu annuel.")
        return cleaned


class ApiApplicationForm(CreditApplicationForm):
    """Même validation pour l'API, le consentement étant porté par le SI amont."""

    consent = None
    # En JSON, l'incident antérieur arrive en booléen (true/false) ou 0/1.
    prior_default = forms.BooleanField(required=False)


class DecisionForm(forms.Form):
    decision = forms.ChoiceField(
        label="Décision",
        choices=[(CreditApplication.Status.APPROVED, "Accorder"), (CreditApplication.Status.REJECTED, "Refuser")],
        widget=forms.RadioSelect,
    )
    comment = forms.CharField(label="Motivation", required=False, max_length=2000,
                              widget=forms.Textarea(attrs={"rows": 3}))


class ApplicationFilterForm(forms.Form):
    q = forms.CharField(label="Recherche", required=False,
                        widget=forms.TextInput(attrs={"placeholder": "Dossier, n° client, nom…"}))
    status = forms.ChoiceField(label="Statut", required=False,
                               choices=[("", "Tous les statuts")] + list(CreditApplication.Status.choices))
    recommendation = forms.ChoiceField(label="Recommandation", required=False,
                                       choices=[("", "Toutes")] + [("ACCEPT", "Favorable"), ("REVIEW", "Examen requis"),
                                                                   ("REJECT", "Défavorable")])
    start = forms.DateField(label="Du", required=False, widget=forms.DateInput(attrs={"type": "date"}))
    end = forms.DateField(label="Au", required=False, widget=forms.DateInput(attrs={"type": "date"}))
