"""
Calculs financiers d'un crédit amortissable (fonctions pures, sans I/O).

Toutes les grandeurs monétaires sont manipulées en `Decimal` et arrondies
au centime selon la règle bancaire usuelle (ROUND_HALF_UP).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def to_money(value) -> Decimal:
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


def monthly_payment(principal, annual_rate_pct, months: int) -> Decimal:
    """Mensualité constante d'un prêt amortissable (formule d'annuité)."""
    principal = Decimal(str(principal))
    if months <= 0:
        raise ValueError("La durée doit être strictement positive.")
    r = Decimal(str(annual_rate_pct)) / Decimal(1200)
    if r == 0:
        return to_money(principal / months)
    factor = (1 + r) ** months
    return to_money(principal * r * factor / (factor - 1))


@dataclass(frozen=True)
class ScheduleLine:
    period: int
    payment: Decimal
    interest: Decimal
    principal: Decimal
    remaining: Decimal


def amortization_schedule(principal, annual_rate_pct, months: int) -> list[ScheduleLine]:
    """Tableau d'amortissement ; la dernière échéance absorbe l'écart
    d'arrondi pour solder exactement le capital."""
    remaining = to_money(principal)
    payment = monthly_payment(principal, annual_rate_pct, months)
    r = Decimal(str(annual_rate_pct)) / Decimal(1200)
    lines = []
    for period in range(1, months + 1):
        interest = to_money(remaining * r)
        principal_part = payment - interest
        if period == months:
            principal_part = remaining
            current_payment = principal_part + interest
        else:
            current_payment = payment
        remaining = to_money(remaining - principal_part)
        lines.append(ScheduleLine(period, to_money(current_payment), interest, to_money(principal_part), remaining))
    return lines


def total_interest(principal, annual_rate_pct, months: int) -> Decimal:
    return sum((line.interest for line in amortization_schedule(principal, annual_rate_pct, months)), Decimal("0"))


def debt_to_income_pct(annual_income, existing_monthly_charges, new_monthly_payment) -> Decimal:
    """Taux d'effort (%) après octroi : charges de crédit / revenu mensuel."""
    monthly_income = Decimal(str(annual_income)) / 12
    if monthly_income <= 0:
        return Decimal("100.00")
    charges = Decimal(str(existing_monthly_charges)) + Decimal(str(new_monthly_payment))
    return (charges / monthly_income * 100).quantize(CENT, rounding=ROUND_HALF_UP)


def remaining_income(annual_income, existing_monthly_charges, new_monthly_payment) -> Decimal:
    """Reste à vivre mensuel après remboursement de toutes les charges de crédit."""
    monthly_income = Decimal(str(annual_income)) / 12
    return to_money(monthly_income - Decimal(str(existing_monthly_charges)) - Decimal(str(new_monthly_payment)))


def expected_loss(pd_, lgd, ead) -> Decimal:
    """Perte attendue bâloise : EL = PD × LGD × EAD."""
    return to_money(Decimal(str(pd_)) * Decimal(str(lgd)) * Decimal(str(ead)))
