import itertools

import pytest

from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


BASELINE_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


def score_with(**changes):
    return score_transaction({**BASELINE_TX, **changes})


def test_baseline_transaction_is_low_risk():
    assert score_with() == 0


def test_high_risk_device_adds_risk():
    assert score_with(device_risk_score=85) == 25
    assert score_with(device_risk_score=85) > score_with(device_risk_score=50)


def test_international_adds_risk():
    assert score_with(is_international=1) == 15


def test_high_velocity_adds_risk():
    assert score_with(velocity_24h=8) == 20
    assert score_with(velocity_24h=8) > score_with(velocity_24h=4)


def test_prior_chargebacks_add_risk():
    assert score_with(prior_chargebacks=1) == 5
    assert score_with(prior_chargebacks=3) == 20


def test_transaction_with_all_warning_signs_is_high_risk():
    tx = {
        "device_risk_score": 85,
        "is_international": 1,
        "amount_usd": 1400,
        "velocity_24h": 8,
        "failed_logins_24h": 7,
        "prior_chargebacks": 1,
    }
    assert score_transaction(tx) == 100
    assert label_risk(score_transaction(tx)) == "high"


# --- Exact cut-offs: one point either side of each threshold -----------------


@pytest.mark.parametrize(
    "field, value, expected",
    [
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        ("prior_chargebacks", 0, 0),
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
    ],
)
def test_rule_thresholds(field, value, expected):
    assert score_with(**{field: value}) == expected


@pytest.mark.parametrize(
    "score, expected",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
)
def test_label_boundaries(score, expected):
    assert label_risk(score) == expected


# --- A worse warning sign must never lower the score -------------------------

WORSENING_VALUES = {
    "device_risk_score": [0, 39, 40, 69, 70, 100],
    "is_international": [0, 1],
    "amount_usd": [0, 499.99, 500, 999.99, 1000, 10000],
    "velocity_24h": [0, 2, 3, 5, 6, 50],
    "failed_logins_24h": [0, 1, 2, 4, 5, 50],
    "prior_chargebacks": [0, 1, 2, 10],
}

MODERATE_TX = {
    "device_risk_score": 50,
    "is_international": 0,
    "amount_usd": 600,
    "velocity_24h": 3,
    "failed_logins_24h": 2,
    "prior_chargebacks": 1,
}


@pytest.mark.parametrize("starting_tx", [BASELINE_TX, MODERATE_TX], ids=["clean", "moderate"])
@pytest.mark.parametrize("field", list(WORSENING_VALUES))
def test_worse_warning_sign_never_lowers_score(starting_tx, field):
    scores = [
        score_transaction({**starting_tx, field: value}) for value in WORSENING_VALUES[field]
    ]
    assert scores == sorted(scores), f"{field} lowered the score: {scores}"


# --- Score always stays between 0 and 100 ------------------------------------

def test_score_always_between_0_and_100():
    fields = list(WORSENING_VALUES)
    for values in itertools.product(*WORSENING_VALUES.values()):
        score = score_transaction(dict(zip(fields, values)))
        assert 0 <= score <= 100
