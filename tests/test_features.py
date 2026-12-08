import pandas as pd
import pytest

from features import build_model_frame


def make_accounts():
    return pd.DataFrame(
        {
            "account_id": [1, 2],
            "country": ["US", "GB"],
            "prior_chargebacks": [0, 2],
        }
    )


def make_transactions():
    return pd.DataFrame(
        {
            "transaction_id": [10, 11, 12],
            "account_id": [1, 2, 999],  # 999 is not in the accounts file
            "amount_usd": [50.0, 1200.0, 300.0],
            "failed_logins_24h": [0, 3, 1],
        }
    )


def test_unknown_account_is_flagged():
    frame = build_model_frame(make_transactions(), make_accounts())
    flags = dict(zip(frame["transaction_id"], frame["is_unknown_account"]))
    assert flags == {10: 0, 11: 0, 12: 1}


def test_scoring_frame_keeps_one_row_per_transaction():
    accounts = pd.concat([make_accounts(), make_accounts().iloc[[0]]])  # exact duplicate row
    frame = build_model_frame(make_transactions(), accounts)
    assert len(frame) == 3
    assert frame["transaction_id"].is_unique


def test_conflicting_duplicate_accounts_raise_clear_error():
    accounts = make_accounts()
    conflicting = accounts.iloc[[0]].assign(prior_chargebacks=5)
    with pytest.raises(ValueError, match="account_id"):
        build_model_frame(make_transactions(), pd.concat([accounts, conflicting]))
