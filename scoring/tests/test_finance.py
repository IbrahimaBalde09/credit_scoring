from decimal import Decimal

import pytest

from scoring import finance


def test_monthly_payment_matches_reference_value():
    # 10 000 € sur 36 mois à 5 % : mensualité de référence 299,71 €
    assert finance.monthly_payment(10000, 5, 36) == Decimal("299.71")


def test_zero_rate_is_linear():
    assert finance.monthly_payment(1200, 0, 12) == Decimal("100.00")


def test_invalid_duration():
    with pytest.raises(ValueError):
        finance.monthly_payment(1000, 5, 0)


def test_schedule_fully_amortizes_principal():
    schedule = finance.amortization_schedule(15000, 6.2, 48)
    assert len(schedule) == 48
    assert schedule[-1].remaining == Decimal("0.00")
    assert sum(line.principal for line in schedule) == Decimal("15000.00")


def test_debt_to_income_and_remaining_income():
    # revenu 3 000 €/mois, charges 300 + mensualité 600 -> 30 %, RAV 2 100 €
    assert finance.debt_to_income_pct(36000, 300, 600) == Decimal("30.00")
    assert finance.remaining_income(36000, 300, 600) == Decimal("2100.00")


def test_expected_loss():
    assert finance.expected_loss(0.05, 0.45, 10000) == Decimal("225.00")
