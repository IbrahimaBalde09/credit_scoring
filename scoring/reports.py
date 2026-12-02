"""Fiche de décision crédit au format PDF (pièce du dossier de crédit)."""
import io

from django.utils import timezone
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#0f2a44")
LINE = colors.HexColor("#d9dee5")
MUTED = colors.HexColor("#5b6675")
TONES = {"ACCEPT": "#1d7a4d", "REVIEW": "#a76a00", "REJECT": "#b42318",
         "APPROVED": "#1d7a4d", "REJECTED": "#b42318"}


def _eur(v) -> str:
    return f"{float(v):,.2f} €".replace(",", " ").replace(".", ",")


def _table(rows, widths, header=False):
    t = Table(rows, colWidths=widths)
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def application_pdf(app, events) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title=f"Fiche de décision {app.reference}", author="Crédit Scoring")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], alignment=0, fontSize=17, textColor=NAVY, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    small = ParagraphStyle("small", parent=ss["Normal"], fontSize=8, textColor=MUTED)
    body = ParagraphStyle("body", parent=ss["Normal"], fontSize=8.5, leading=11)
    right = ParagraphStyle("right", parent=small, alignment=TA_RIGHT)

    w = doc.width
    el = []
    el.append(Table([[Paragraph("Fiche de décision crédit", h1),
                      Paragraph(f"Édité le {timezone.localtime():%d/%m/%Y %H:%M}<br/>Document confidentiel", right)]],
                    colWidths=[w * 0.65, w * 0.35]))
    el.append(Paragraph(f"Dossier <b>{app.reference}</b> · Client <b>{app.customer.reference}</b> "
                        f"{app.customer.display_name} · Demande du "
                        f"{timezone.localtime(app.created_at):%d/%m/%Y}", body))

    status_tone = TONES.get(app.status, "#5b6675")
    reco_tone = TONES[app.recommendation]
    summary = Table([[
        Paragraph(f"<font size=7 color='#5b6675'>STATUT</font><br/><font size=12 color='{status_tone}'>"
                  f"<b>{app.get_status_display()}</b></font>", body),
        Paragraph(f"<font size=7 color='#5b6675'>RECOMMANDATION</font><br/><font size=12 color='{reco_tone}'>"
                  f"<b>{app.get_recommendation_display()}</b></font>", body),
        Paragraph(f"<font size=7 color='#5b6675'>PROBABILITÉ DE DÉFAUT</font><br/><font size=12>"
                  f"<b>{app.probability_pct:.2f} %</b></font>", body),
        Paragraph(f"<font size=7 color='#5b6675'>NOTE INTERNE</font><br/><font size=12><b>{app.rating} / 10"
                  f"</b></font>", body),
    ]], colWidths=[w / 4] * 4)
    summary.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.6, LINE),
                                 ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    el += [Spacer(1, 10), summary]

    el.append(Paragraph("Caractéristiques du prêt", h2))
    el.append(_table([
        ["Montant", _eur(app.amount), "Durée", f"{app.duration_months} mois"],
        ["Taux nominal", f"{app.interest_rate} %", "Mensualité", _eur(app.monthly_payment)],
        ["Objet", app.get_purpose_display(), "Cotation", app.loan_grade],
    ], [w * 0.2, w * 0.3, w * 0.2, w * 0.3]))

    el.append(Paragraph("Situation de l'emprunteur", h2))
    el.append(_table([
        ["Âge", f"{app.age} ans", "Logement", app.get_home_ownership_display()],
        ["Revenu annuel", _eur(app.annual_income), "Charges existantes", f"{_eur(app.monthly_charges)} / mois"],
        ["Ancienneté pro.", f"{app.employment_length} ans", "Historique crédit", f"{app.credit_history_length} ans"],
        ["Taux d'effort après crédit", f"{app.debt_to_income} %", "Reste à vivre", f"{_eur(app.remaining_income)} / mois"],
        ["Incident antérieur", "Oui" if app.prior_default else "Non", "Perte attendue", _eur(app.expected_loss)],
    ], [w * 0.2, w * 0.3, w * 0.2, w * 0.3]))

    el.append(Paragraph("Règles de politique de crédit", h2))
    if app.rule_results:
        rows = [["Code", "Règle", "Effet", "Détail"]]
        for r in app.rule_results:
            rows.append([r["code"], Paragraph(r["label"], body), r["severity"], Paragraph(r["detail"], body)])
        el.append(_table(rows, [w * 0.08, w * 0.27, w * 0.1, w * 0.55], header=True))
    else:
        el.append(Paragraph("Aucune règle déclenchée.", body))

    shap = app.explanation or {}
    if shap.get("enabled"):
        el.append(Paragraph("Principaux facteurs explicatifs du score (SHAP)", h2))
        rows = [["Facteur", "Effet sur le risque", "Contribution"]]
        for item in shap.get("risk_up", [])[:5]:
            rows.append([Paragraph(item["feature"], body), "Aggravant", f"+{item['impact']:.3f}"])
        for item in shap.get("risk_down", [])[:5]:
            rows.append([Paragraph(item["feature"], body), "Atténuant", f"{item['impact']:.3f}"])
        el.append(_table(rows, [w * 0.55, w * 0.25, w * 0.2], header=True))

    el.append(Paragraph("Décision", h2))
    rows = []
    if app.decided_by:
        rows.append(["Proposition", f"{'Accord' if app.proposed_decision == 'APPROVED' else 'Refus'}"
                     f"{' (dérogation)' if app.is_override else ''} — {app.decided_by.get_username()}, "
                     f"{timezone.localtime(app.decided_at):%d/%m/%Y %H:%M}"])
        rows.append(["Motivation", Paragraph(app.decision_comment or "—", body)])
    if app.validated_by:
        rows.append(["Validation", f"{app.get_status_display()} — {app.validated_by.get_username()}, "
                     f"{timezone.localtime(app.validated_at):%d/%m/%Y %H:%M}"])
        rows.append(["Commentaire", Paragraph(app.validation_comment or "—", body)])
    if not rows:
        rows.append(["", "Dossier en attente de décision."])
    el.append(_table(rows, [w * 0.2, w * 0.8]))

    el.append(Paragraph("Piste d'audit", h2))
    rows = [["Horodatage", "Acteur", "Action", "Empreinte"]]
    for e in events:
        rows.append([f"{timezone.localtime(e.timestamp):%d/%m/%Y %H:%M:%S}", e.actor_label,
                     e.get_action_display(), e.hash[:16] + "…"])
    el.append(_table(rows, [w * 0.22, w * 0.2, w * 0.33, w * 0.25], header=True))

    el.append(Spacer(1, 14))
    el.append(Paragraph(
        f"Modèle {app.model_version}. Le score est un outil d'aide à la décision : la décision finale est prise "
        "par une personne habilitée (RGPD, art. 22). Le client peut obtenir les principaux motifs de la décision "
        "et en demander le réexamen.", small))

    doc.build(el)
    return buf.getvalue()
