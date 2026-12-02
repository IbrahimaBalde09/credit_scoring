import pytest
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group

from scoring import roles

VALID = {
    "customer_reference": "CLT-0001",
    "last_name": "Diallo",
    "first_name": "Awa",
    "email": "",
    "age": 35,
    "annual_income": 48000,
    "monthly_charges": 200,
    "home_ownership": "MORTGAGE",
    "employment_length": 8,
    "credit_history_length": 9,
    "prior_default": False,
    "amount": 8000,
    "duration_months": 36,
    "interest_rate": 7.5,
    "purpose": "HOMEIMPROVEMENT",
    "loan_grade": "A",
}

RISKY = {
    **VALID,
    "customer_reference": "CLT-0002",
    "age": 23,
    "annual_income": 14000,
    "monthly_charges": 150,
    "home_ownership": "RENT",
    "employment_length": 0,
    "credit_history_length": 2,
    "prior_default": True,
    "amount": 9000,
    "interest_rate": 19.5,
    "purpose": "DEBTCONSOLIDATION",
    "loan_grade": "F",
}


def make_user(username, role=None):
    roles.ensure_roles()
    user = get_user_model().objects.create_user(username=username, password="Pwd-test-12345!")
    if role:
        user.groups.add(Group.objects.get(name=role))
    return get_user_model().objects.get(pk=user.pk)


@pytest.fixture
def analyst(db):
    return make_user("ana", roles.ANALYST)


@pytest.fixture
def analyst2(db):
    return make_user("ana2", roles.ANALYST)


@pytest.fixture
def risk(db):
    return make_user("risk", roles.RISK_MANAGER)


@pytest.fixture
def risk2(db):
    return make_user("risk2", roles.RISK_MANAGER)


@pytest.fixture
def auditor(db):
    return make_user("audit", roles.AUDITOR)
