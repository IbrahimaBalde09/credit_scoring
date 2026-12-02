"""Fiche de décision crédit au format PDF (pièce du dossier de crédit).

Mise en page de document bureautique : polices Carlito (texte, tableaux,
compatible Calibri) et Caladea (titres, compatible Cambria) embarquées
dans ``scoring/fonts``, sections numérotées, tableaux au style tableur
(en-tête foncé, lignes alternées, quadrillage fin, montants alignés à
droite, ligne de total), pagination « Page x / y ».
"""
import io
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from django.utils import timezone
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Flowable, Frame, KeepTogether, PageTemplate, Paragraph, Spacer, Table,
    TableStyle,
)

from . import finance
from .models import GRADE_CHOICES, HOME_OWNERSHIP_CHOICES, PURPOSE_CHOICES

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Palette « tableur » : bleu foncé d'en-tête, bandes bleu très clair, quadrillage gris-bleu.
NAVY = colors.HexColor("#1f3864")
NAVY_2 = colors.HexColor("#2f5496")
BAND = colors.HexColor("#eef3fa")
LABEL_BG = colors.HexColor("#f2f4f7")
TOTAL_BG = colors.HexColor("#d9e1f2")
GRID = colors.HexColor("#b4c6e7")
INK = colors.HexColor("#1b1f24")
MUTED = colors.HexColor("#5f6b7a")
GOLD = colors.HexColor("#b98b3e")
TONES = {"ACCEPT": "#1d7a4d", "REVIEW": "#a76a00", "REJECT": "#b42318", "INFO": "#2f5496",
         "APPROVED": "#1d7a4d", "REJECTED": "#b42318",
         "PENDING_DECISION": "#a76a00", "PENDING_VALIDATION": "#a76a00"}
SEVERITY_LABELS = {"INFO": "Information", "ACCEPT": "Conforme", "REVIEW": "Examen", "REJECT": "Refus"}
NBSP = " "
# Libellés français des modalités, pour afficher « Logement = Locataire » plutôt que « = RENT ».
CODE_LABELS = {code: label for code, label in [*HOME_OWNERSHIP_CHOICES, *PURPOSE_CHOICES, *GRADE_CHOICES]}


# --------------------------------------------------------------------------- Polices
@lru_cache(maxsize=1)
def _fonts() -> dict:
    """Enregistre les polices embarquées ; repli sur Helvetica/Times si absentes."""
    try:
        for name, file in [("Carlito", "Carlito-Regular"), ("Carlito-Bold", "Carlito-Bold"),
                           ("Carlito-Italic", "Carlito-Italic"), ("Carlito-BoldItalic", "Carlito-BoldItalic"),
                           ("Caladea", "Caladea-Regular"), ("Caladea-Bold", "Caladea-Bold"),
                           ("Caladea-Italic", "Caladea-Italic")]:
            pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / f"{file}.ttf")))
        pdfmetrics.registerFontFamily("Carlito", normal="Carlito", bold="Carlito-Bold",
                                      italic="Carlito-Italic", boldItalic="Carlito-BoldItalic")
        pdfmetrics.registerFontFamily("Caladea", normal="Caladea", bold="Caladea-Bold",
                                      italic="Caladea-Italic", boldItalic="Caladea-Bold")
        return {"body": "Carlito", "bold": "Carlito-Bold", "italic": "Carlito-Italic",
                "title": "Caladea-Bold", "title_regular": "Caladea"}
    except Exception:  # police manquante : le document reste lisible
        return {"body": "Helvetica", "bold": "Helvetica-Bold", "italic": "Helvetica-Oblique",
                "title": "Times-Bold", "title_regular": "Times-Roman"}


# --------------------------------------------------------------------------- Formats
def _num(value, decimals=2) -> str:
    """Format français : 12 345,67 (espaces insécables)."""
    s = f"{float(value):,.{decimals}f}"
    return s.replace(",", NBSP).replace(".", ",")


def _eur(value, decimals=2) -> str:
    return f"{_num(value, decimals)}{NBSP}€"


def _pct(value, decimals=2) -> str:
    return f"{_num(value, decimals)}{NBSP}%"


def _dt(value, with_time=True) -> str:
    return f"{timezone.localtime(value):%d/%m/%Y %H:%M}" if with_time else f"{timezone.localtime(value):%d/%m/%Y}"


def _feature_label(text: str) -> str:
    for sep in (" = ", " ≠ "):
        if sep in text:
            name, code = text.split(sep, 1)
            return f"{name}{sep}{CODE_LABELS.get(code, code)}"
    return text


def _esc(text) -> str:
    return (str(text) if text is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --------------------------------------------------------------------------- Styles
class _Styles:
    def __init__(self):
        f = _fonts()
        self.f = f
        self.title = ParagraphStyle("title", fontName=f["title"], fontSize=21, leading=25, textColor=NAVY)
        self.subtitle = ParagraphStyle("subtitle", fontName=f["body"], fontSize=10.5, leading=14, textColor=MUTED)
        self.h2 = ParagraphStyle("h2", fontName=f["title"], fontSize=13, leading=16, textColor=NAVY,
                                 spaceBefore=0, spaceAfter=0)
        self.body = ParagraphStyle("body", fontName=f["body"], fontSize=9.5, leading=12.5, textColor=INK)
        self.cell = ParagraphStyle("cell", fontName=f["body"], fontSize=9, leading=11.5, textColor=INK)
        self.cell_bold = ParagraphStyle("cell_bold", parent=self.cell, fontName=f["bold"])
        self.cell_right = ParagraphStyle("cell_right", parent=self.cell, alignment=TA_RIGHT)
        self.cell_center = ParagraphStyle("cell_center", parent=self.cell, alignment=TA_CENTER)
        self.head = ParagraphStyle("head", parent=self.cell, fontName=f["bold"], textColor=colors.white)
        self.head_right = ParagraphStyle("head_right", parent=self.head, alignment=TA_RIGHT)
        self.head_center = ParagraphStyle("head_center", parent=self.head, alignment=TA_CENTER)
        self.small = ParagraphStyle("small", fontName=f["body"], fontSize=8, leading=10.5, textColor=MUTED)
        self.small_right = ParagraphStyle("small_right", parent=self.small, alignment=TA_RIGHT)
        self.kpi_label = ParagraphStyle("kpi_label", fontName=f["bold"], fontSize=7.5, leading=9,
                                        textColor=MUTED, alignment=TA_LEFT)
        self.kpi_value = ParagraphStyle("kpi_value", fontName=f["title"], fontSize=15, leading=18, textColor=INK)
        self.kpi_foot = ParagraphStyle("kpi_foot", fontName=f["body"], fontSize=8, leading=10, textColor=MUTED)


# --------------------------------------------------------------------------- Éléments graphiques
class SectionTitle(Flowable):
    """Titre de section numéroté, souligné d'un filet bleu et d'une amorce dorée."""

    def __init__(self, number, text, styles, width):
        super().__init__()
        self.number, self.text, self.s, self.width = number, text, styles, width
        self.height = 24

    def wrap(self, *_):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setFillColor(NAVY)
        c.setFont(self.s.f["title"], 13)
        c.drawString(0, 8, f"{self.number}.")
        c.drawString(18, 8, self.text)
        c.setStrokeColor(GRID)
        c.setLineWidth(0.6)
        c.line(0, 2, self.width, 2)
        c.setStrokeColor(GOLD)
        c.setLineWidth(1.8)
        c.line(0, 2, 42, 2)


class DataBar(Flowable):
    """Barre de données dans une cellule, à la manière d'une mise en forme conditionnelle."""

    def __init__(self, ratio, color, width=80, height=8):
        super().__init__()
        self.ratio, self.color, self.width, self.height = max(0.0, min(1.0, ratio)), color, width, height

    def wrap(self, *_):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.setFillColor(colors.HexColor("#edf0f4"))
        c.setStrokeColor(colors.HexColor("#edf0f4"))
        c.rect(0, 0, self.width, self.height, fill=1, stroke=0)
        c.setFillColor(self.color)
        c.rect(0, 0, max(1.5, self.width * self.ratio), self.height, fill=1, stroke=0)


class NumberedCanvas(rl_canvas.Canvas):
    """Canevas différé pour écrire « Page x / y » une fois le nombre de pages connu."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_pages = []

    def showPage(self):
        self._saved_pages.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_pages)
        for state in self._saved_pages:
            self.__dict__.update(state)
            self._draw_page_number(total)
            super().showPage()
        super().save()

    def _draw_page_number(self, total):
        f = _fonts()
        self.setFont(f["body"], 8)
        self.setFillColor(MUTED)
        self.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Page {self._pageNumber} / {total}")


# --------------------------------------------------------------------------- Tableaux style tableur
def _grid_table(rows, widths, s, *, align=None, total=False, zebra=True, repeat_header=True):
    """Tableau avec ligne d'en-tête : quadrillage fin, bandes alternées, total optionnel.

    ``align`` : liste par colonne parmi "L", "R", "C" (défaut "L").
    """
    align = align or ["L"] * len(widths)
    head_style = {"L": s.head, "R": s.head_right, "C": s.head_center}
    cell_style = {"L": s.cell, "R": s.cell_right, "C": s.cell_center}
    data = []
    for i, row in enumerate(rows):
        out = []
        for j, value in enumerate(row):
            if isinstance(value, Flowable):
                out.append(value)
                continue
            if i == 0:
                st = head_style[align[j]]
            elif total and i == len(rows) - 1:
                st = ParagraphStyle(f"tot{j}", parent=cell_style[align[j]], fontName=s.f["bold"])
            else:
                st = cell_style[align[j]]
            out.append(Paragraph(str(value), st))  # valeurs déjà échappées par l'appelant
        data.append(out)

    t = Table(data, colWidths=widths, repeatRows=1 if repeat_header else 0)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 1, NAVY),
        ("GRID", (0, 1), (-1, -1), 0.5, GRID),
        ("BOX", (0, 0), (-1, -1), 0.8, NAVY_2),
        ("LINEAFTER", (0, 0), (-2, 0), 0.5, colors.HexColor("#3c5a91")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    last_body = len(rows) - (2 if total else 1)
    if zebra:
        for r in range(2, last_body + 1, 2):
            style.append(("BACKGROUND", (0, r), (-1, r), BAND))
    if total:
        style += [("BACKGROUND", (0, -1), (-1, -1), TOTAL_BG),
                  ("LINEABOVE", (0, -1), (-1, -1), 1.2, NAVY)]
    t.setStyle(TableStyle(style))
    return t


def _kv_table(pairs, width, s):
    """Tableau « libellé / valeur » sur deux paires de colonnes, libellés sur fond gris."""
    rows = []
    for i in range(0, len(pairs), 2):
        chunk = pairs[i:i + 2] + [("", "")] * (2 - len(pairs[i:i + 2]))
        row = []
        for label, value in chunk:
            row += [Paragraph(_esc(label), ParagraphStyle("lbl", parent=s.cell, textColor=MUTED)),
                    Paragraph(f"<b>{_esc(value)}</b>" if value != "" else "", s.cell_right)]
        rows.append(row)
    lw, vw = width * 0.25, width * 0.25
    t = Table(rows, colWidths=[lw, vw, lw, vw])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, GRID),
        ("BOX", (0, 0), (-1, -1), 0.8, NAVY_2),
        ("BACKGROUND", (0, 0), (0, -1), LABEL_BG),
        ("BACKGROUND", (2, 0), (2, -1), LABEL_BG),
        ("LINEAFTER", (1, 0), (1, -1), 1, NAVY_2),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def _section(number, title, s, width, *content):
    """Titre + contenu insécables (pas de titre orphelin en bas de page)."""
    return [CondPageBreak(4 * cm), KeepTogether([SectionTitle(number, title, s, width), Spacer(1, 7), *content]),
            Spacer(1, 14)]


# --------------------------------------------------------------------------- Sections
def _kpis(app, s, width):
    status_tone = TONES.get(app.status, "#5f6b7a")
    reco_tone = TONES.get(app.recommendation, "#5f6b7a")

    def cell(label, value, foot, tone=None):
        size = 15 if len(value) <= 16 else 12.5  # un libellé long tient sur une ligne
        value_style = ParagraphStyle("v", parent=s.kpi_value, fontSize=size, leading=size + 3,
                                     textColor=colors.HexColor(tone) if tone else INK)
        return [Paragraph(label.upper(), s.kpi_label), Spacer(1, 3), Paragraph(value, value_style),
                Spacer(1, 2), Paragraph(foot, s.kpi_foot)]

    model_reco = dict(app._meta.get_field("model_recommendation").choices).get(app.model_recommendation, "")
    row = [
        cell("Statut du dossier", _esc(app.get_status_display()),
             "Dérogation" if app.is_override else "Sans dérogation", status_tone),
        cell("Recommandation", _esc(app.get_recommendation_display()), f"Modèle seul : {_esc(model_reco)}", reco_tone),
        cell("Probabilité de défaut", _pct(app.probability_pct), f"Note interne {app.rating} / 10"),
        cell("Perte attendue", _eur(app.expected_loss), "PD × LGD × EAD"),
    ]
    t = Table([row], colWidths=[width / 4] * 4)
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, NAVY_2),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, GRID),
        ("LINEABOVE", (0, 0), (-1, 0), 2.5, NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
    ]))
    return t


def _schedule_by_year(app, s, width):
    """Échéancier agrégé par année, avec ligne de total."""
    lines = finance.amortization_schedule(app.amount, app.interest_rate, app.duration_months)
    rows = [["Année", "Échéances", "Mensualités versées", "Intérêts", "Capital remboursé", "Capital restant dû"]]
    tot_pay = tot_int = tot_cap = Decimal("0")
    for year in range(0, (len(lines) + 11) // 12):
        chunk = lines[year * 12:(year + 1) * 12]
        pay = sum((ln.payment for ln in chunk), Decimal("0"))
        interest = sum((ln.interest for ln in chunk), Decimal("0"))
        capital = sum((ln.principal for ln in chunk), Decimal("0"))
        tot_pay, tot_int, tot_cap = tot_pay + pay, tot_int + interest, tot_cap + capital
        rows.append([f"Année {year + 1}", f"{chunk[0].period} à {chunk[-1].period}", _eur(pay), _eur(interest),
                     _eur(capital), _eur(chunk[-1].remaining)])
    rows.append(["Total", f"{len(lines)} mois", _eur(tot_pay), _eur(tot_int), _eur(tot_cap), _eur(0)])
    widths = [width * x for x in (0.12, 0.13, 0.20, 0.17, 0.19, 0.19)]
    return _grid_table(rows, widths, s, align=["L", "C", "R", "R", "R", "R"], total=True), tot_int


def _rules(app, s, width):
    rows = [["Code", "Règle de politique", "Effet", "Constat"]]
    for r in app.rule_results:
        tone = TONES.get(r.get("severity"), "#5f6b7a")
        label = SEVERITY_LABELS.get(r.get("severity"), r.get("severity", ""))
        rows.append([f"<b>{_esc(r['code'])}</b>", _esc(r["label"]),
                     f"<font color='{tone}'><b>{_esc(label)}</b></font>", _esc(r["detail"])])
    widths = [width * x for x in (0.08, 0.32, 0.12, 0.48)]
    return _grid_table(rows, widths, s, align=["C", "L", "C", "L"])


def _shap(app, s, width):
    shap = app.explanation or {}
    up, down = shap.get("risk_up", [])[:5], shap.get("risk_down", [])[:5]
    peak = max([abs(i["impact"]) for i in up + down] or [1]) or 1
    bar_w = width * 0.22 - 12
    rows = [["Facteur", "Effet sur le risque", "Contribution", "Intensité"]]
    for item, tone, label in [(i, "#b42318", "Aggravant") for i in up] + [(i, "#1d7a4d", "Atténuant") for i in down]:
        rows.append([_esc(_feature_label(item["feature"])), f"<font color='{tone}'><b>{label}</b></font>",
                     f"{'+' if item['impact'] > 0 else ''}{_num(item['impact'], 3)}",
                     DataBar(abs(item["impact"]) / peak, colors.HexColor(tone), width=bar_w)])
    widths = [width * x for x in (0.44, 0.17, 0.17, 0.22)]
    return _grid_table(rows, widths, s, align=["L", "C", "R", "L"])


def _decision(app, s, width):
    rows = [["Étape", "Décision", "Auteur", "Date", "Motivation"]]
    if app.decided_by:
        proposal = "Accord" if app.proposed_decision == "APPROVED" else "Refus"
        rows.append(["Proposition analyste", f"<b>{proposal}{' (dérogation)' if app.is_override else ''}</b>",
                     _esc(app.decided_by.get_full_name() or app.decided_by.get_username()),
                     _dt(app.decided_at), _esc(app.decision_comment or "—")])
    if app.validated_by:
        tone = TONES.get(app.status, "#5f6b7a")
        rows.append(["Validation (4 yeux)", f"<font color='{tone}'><b>{_esc(app.get_status_display())}</b></font>",
                     _esc(app.validated_by.get_full_name() or app.validated_by.get_username()),
                     _dt(app.validated_at), _esc(app.validation_comment or "—")])
    if len(rows) == 1:
        rows.append(["—", "<i>En attente de décision</i>", "—", "—", "—"])
    widths = [width * x for x in (0.18, 0.16, 0.17, 0.15, 0.34)]
    return _grid_table(rows, widths, s, align=["L", "L", "L", "C", "L"])


def _signatures(app, s, width):
    def box(title, user, when):
        name = (user.get_full_name() or user.get_username()) if user else ""
        date = _dt(when, with_time=False) if when else ""
        return [Paragraph(f"<b>{title}</b>", s.cell), Spacer(1, 4),
                Paragraph(f"Nom : {_esc(name)}", s.small), Paragraph(f"Date : {date}", s.small),
                Spacer(1, 26), Paragraph("Signature", s.small)]

    t = Table([[box("Visa de l'analyste crédit", app.decided_by, app.decided_at),
                box("Visa du validateur (risk manager)", app.validated_by, app.validated_at)]],
              colWidths=[width / 2, width / 2], hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BOX", (0, 0), (0, 0), 0.6, GRID), ("BOX", (1, 0), (1, 0), 0.6, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
    ]))
    return t


def _audit(events, s, width):
    rows = [["N°", "Horodatage", "Acteur", "Action", "Empreinte SHA-256"]]
    for n, e in enumerate(events, 1):
        rows.append([str(n), f"{timezone.localtime(e.timestamp):%d/%m/%Y %H:%M:%S}", _esc(e.actor_label),
                     _esc(e.get_action_display()), f"<font name='Courier' size='7.5'>{e.hash[:24]}…</font>"])
    if len(rows) == 1:
        rows.append(["—", "—", "—", "Aucun événement", "—"])
    widths = [width * x for x in (0.06, 0.2, 0.18, 0.26, 0.30)]
    return _grid_table(rows, widths, s, align=["C", "C", "L", "L", "L"])


# --------------------------------------------------------------------------- Document
def _page_decor(app, s):
    """En-tête et pied de page dessinés sur chaque page."""
    printed = timezone.localtime()

    def draw(canvas, doc):
        w, h = A4
        left, right = doc.leftMargin, w - doc.rightMargin
        canvas.saveState()
        # Bandeau supérieur
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 0.55 * cm, w, 0.55 * cm, fill=1, stroke=0)
        canvas.setFillColor(GOLD)
        canvas.rect(0, h - 0.62 * cm, w, 0.07 * cm, fill=1, stroke=0)
        canvas.setFont(s.f["title"], 10)
        canvas.setFillColor(NAVY)
        canvas.drawString(left, h - 1.25 * cm, "Crédit Scoring")
        canvas.setFont(s.f["body"], 8.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(left + 72, h - 1.25 * cm, "· Direction des risques · Octroi de crédit à la consommation")
        canvas.drawRightString(right, h - 1.25 * cm, f"Dossier {app.reference}")
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.5)
        canvas.line(left, h - 1.45 * cm, right, h - 1.45 * cm)
        # Pied de page (le numéro de page est ajouté par NumberedCanvas)
        canvas.line(left, 1.45 * cm, right, 1.45 * cm)
        canvas.setFont(s.f["body"], 8)
        canvas.drawString(left, 1.0 * cm, f"Document confidentiel — usage interne · Édité le {printed:%d/%m/%Y à %H:%M}")
        canvas.restoreState()

    return draw


def application_pdf(app, events) -> bytes:
    s = _Styles()
    buf = io.BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                          topMargin=2.1 * cm, bottomMargin=2.0 * cm,
                          title=f"Fiche de décision crédit {app.reference}", author="Crédit Scoring",
                          subject="Fiche de décision crédit", creator="Crédit Scoring")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=_page_decor(app, s))])
    w = doc.width
    customer = app.customer

    el = [
        Spacer(1, 4),
        Table([[Paragraph("Fiche de décision crédit", s.title),
                Paragraph(f"Référence<br/><font name='{s.f['title']}' size='13' color='#1f3864'>"
                          f"{app.reference}</font>", s.small_right)]],
              colWidths=[w * 0.62, w * 0.38],
              style=TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
                                ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)])),
        Spacer(1, 3),
        Paragraph(f"Client <b>{_esc(customer.reference)}</b>"
                  f"{' — ' + _esc(customer.display_name) if customer.display_name else ''}"
                  f" · Demande du {_dt(app.created_at, with_time=False)}"
                  f" · Canal : {_esc(app.get_source_display())}", s.subtitle),
        Spacer(1, 12),
        _kpis(app, s, w),
        Spacer(1, 18),
    ]

    el += _section(1, "Caractéristiques du prêt", s, w, _kv_table([
        ("Montant emprunté", _eur(app.amount)),
        ("Durée", f"{app.duration_months} mois"),
        ("Taux nominal annuel", _pct(app.interest_rate)),
        ("Mensualité", _eur(app.monthly_payment)),
        ("Objet du prêt", app.get_purpose_display()),
        ("Cotation crédit", app.loan_grade),
    ], w, s))

    schedule, total_interest = _schedule_by_year(app, s, w)
    el += _section(2, "Échéancier de remboursement", s, w,
                   Paragraph(f"Coût total des intérêts : <b>{_eur(total_interest)}</b> · Montant total dû : "
                             f"<b>{_eur(Decimal(app.amount) + total_interest)}</b>. Échéances mensuelles constantes, "
                             "la dernière solde l'arrondi.", s.body),
                   Spacer(1, 6), schedule)

    el += _section(3, "Situation de l'emprunteur", s, w, _kv_table([
        ("Âge", f"{app.age} ans"),
        ("Logement", app.get_home_ownership_display()),
        ("Revenu annuel net", _eur(app.annual_income)),
        ("Revenu mensuel net", _eur(Decimal(app.annual_income) / 12)),
        ("Charges de crédit existantes", f"{_eur(app.monthly_charges)} / mois"),
        ("Ancienneté professionnelle", f"{app.employment_length} ans"),
        ("Historique de crédit", f"{app.credit_history_length} ans"),
        ("Incident de paiement antérieur", "Oui" if app.prior_default else "Non"),
        ("Taux d'effort après crédit", _pct(app.debt_to_income)),
        ("Reste à vivre", f"{_eur(app.remaining_income)} / mois"),
    ], w, s))

    rules_block = _rules(app, s, w) if app.rule_results else Paragraph("Aucune règle de politique déclenchée.", s.body)
    el += _section(4, "Règles de politique de crédit", s, w, rules_block)

    number = 5
    if (app.explanation or {}).get("enabled"):
        el += _section(number, "Facteurs explicatifs du score (SHAP)", s, w,
                       Paragraph("Contribution de chaque caractéristique à la probabilité de défaut : un facteur "
                                 "aggravant l'augmente, un facteur atténuant la réduit.", s.body),
                       Spacer(1, 6), _shap(app, s, w))
        number += 1

    el += _section(number, "Décision et contrôle des 4 yeux", s, w, _decision(app, s, w), Spacer(1, 10),
                   _signatures(app, s, w))
    number += 1

    el += _section(number, "Piste d'audit", s, w,
                   Paragraph("Événements du journal d'audit chaîné (SHA-256) relatifs à ce dossier.", s.body),
                   Spacer(1, 6), _audit(events, s, w))

    el.append(Paragraph(
        f"Modèle {_esc(app.model_version)}. Le score est un outil d'aide à la décision : la décision finale est "
        "prise par une personne habilitée (RGPD, art. 22). Le client peut obtenir les principaux motifs de la "
        "décision, présenter ses observations et en demander le réexamen.", s.small))

    doc.build(el, canvasmaker=NumberedCanvas)
    return buf.getvalue()
