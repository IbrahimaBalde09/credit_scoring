import pytest

from scoring import services

from .conftest import RISKY, VALID


def test_model_loaded_with_verified_integrity():
    assert services.model_available()
    assert services.get_model_version().startswith("xgb-")


def test_loan_percent_income_is_recomputed():
    df = services.model_features({**VALID, "amount": 12000, "annual_income": 48000})
    assert df.loc[0, "loan_percent_income"] == pytest.approx(0.25)


def test_internal_rating_scale_is_monotonic():
    ratings = [services.internal_rating(p) for p in (0.001, 0.01, 0.04, 0.1, 0.25, 0.9)]
    assert ratings == sorted(ratings)
    assert ratings[0] == 1 and ratings[-1] == 10


def test_model_recommendation_boundaries():
    assert services.model_recommendation(0.05, 0.1, 0.3) == "ACCEPT"
    assert services.model_recommendation(0.2, 0.1, 0.3) == "REVIEW"
    assert services.model_recommendation(0.3, 0.1, 0.3) == "REJECT"


def test_good_profile_is_favourable():
    result = services.evaluate(VALID)
    assert result["recommendation"] == "ACCEPT"
    assert result["rating"] <= 6
    assert result["shap"]["enabled"]


def test_risky_profile_is_unfavourable():
    result = services.evaluate(RISKY)
    assert result["recommendation"] == "REJECT"
    assert "R04" in {r["code"] for r in result["rules"]}


def test_monotonicity_higher_rate_never_lowers_pd():
    pds = [services.predict_pd({**VALID, "interest_rate": r}) for r in (6, 10, 14, 18, 22)]
    assert pds == sorted(pds)
