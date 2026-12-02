from decimal import Decimal

from scoring.rules import combine, evaluate_rules


def rules(**kw):
    base = dict(age=35, duration_months=36, amount=8000, annual_income=48000,
                dti_pct=Decimal("20"), remaining_income=Decimal("2500"), prior_default=False)
    base.update(kw)
    return {r.code: r.severity for r in evaluate_rules(**base)}


def test_clean_file_triggers_nothing():
    assert rules() == {}


def test_dti_thresholds():
    assert rules(dti_pct=Decimal("36"))["R01"] == "REVIEW"
    assert rules(dti_pct=Decimal("55"))["R01"] == "REJECT"


def test_remaining_income_age_and_default():
    assert rules(remaining_income=Decimal("500"))["R02"] == "REVIEW"
    assert rules(age=70, duration_months=84)["R03"] == "REVIEW"
    assert rules(prior_default=True)["R04"] == "REVIEW"


def test_model_domain_and_delegation():
    r = rules(amount=60000, annual_income=200000)
    assert r["R05"] == "REVIEW"
    assert r["R06"] == "INFO"


def test_rules_never_soften_the_model():
    rs = evaluate_rules(age=35, duration_months=36, amount=8000, annual_income=48000,
                        dti_pct=Decimal("60"), remaining_income=Decimal("2500"), prior_default=False)
    assert combine("ACCEPT", rs) == "REJECT"
    assert combine("REJECT", []) == "REJECT"
    info_only = evaluate_rules(age=35, duration_months=36, amount=30000, annual_income=480000,
                               dti_pct=Decimal("10"), remaining_income=Decimal("9000"), prior_default=False)
    assert combine("ACCEPT", info_only) == "ACCEPT"
