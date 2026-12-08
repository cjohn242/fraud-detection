import pandas as pd
import pytest

import analyze_fraud
from analyze_fraud import load_inputs, score_transactions, summarize_results


def test_duplicate_chargeback_rows_are_counted_once():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    duplicated = pd.concat([chargebacks, chargebacks.iloc[[0]]])

    summary = summarize_results(scored, duplicated)

    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert (summary["chargebacks"] <= summary["transactions"]).all()
    assert summary["transactions"].sum() == len(transactions)


def test_report_warns_about_unknown_accounts(monkeypatch, capsys):
    accounts, transactions, chargebacks = load_inputs()
    transactions = transactions.copy()
    transactions.loc[0, "account_id"] = 9999
    monkeypatch.setattr(
        analyze_fraud, "load_inputs", lambda: (accounts, transactions, chargebacks)
    )

    analyze_fraud.main()

    output = capsys.readouterr().out
    assert "not found in the accounts file" in output
    assert "9999" in output


def load_and_score():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return transactions, chargebacks, scored


def test_report_balances_to_input_totals():
    transactions, chargebacks, scored = load_and_score()
    summary = summarize_results(scored, chargebacks)

    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()


def test_known_answer_on_sample_data():
    """Pins today's correct detection results. Update on purpose if the rules change."""
    transactions, chargebacks, scored = load_and_score()
    fraud_ids = set(chargebacks["transaction_id"])
    labels = dict(zip(scored["transaction_id"], scored["risk_label"]))

    high = {tx for tx, label in labels.items() if label == "high"}
    low = {tx for tx, label in labels.items() if label == "low"}

    assert high == {50003, 50006, 50011, 50013, 50014, 50015, 50019}
    assert high <= fraud_ids, "a legitimate transaction was rated high (false positive)"
    assert not (low & fraud_ids), "a known fraud case was rated low (missed fraud)"
    assert labels[50008] == "medium"


def test_fraud_outcome_column_does_not_affect_scores():
    """chargeback_within_60d is recorded after the fact; scoring must not use it."""
    accounts, transactions, _ = load_inputs()
    flipped = transactions.copy()
    flipped["chargeback_within_60d"] = 1 - flipped["chargeback_within_60d"]

    original_scores = score_transactions(transactions, accounts)["risk_score"]
    flipped_scores = score_transactions(flipped, accounts)["risk_score"]

    assert original_scores.tolist() == flipped_scores.tolist()


# --- Fraud-loss dollars ------------------------------------------------------

def test_fraud_loss_dollars_by_risk_label():
    transactions, chargebacks, scored = load_and_score()
    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    assert summary.loc["high", "fraud_loss_usd"] == pytest.approx(4234.98)
    assert summary.loc["medium", "fraud_loss_usd"] == pytest.approx(620.00)
    assert summary.loc["low", "fraud_loss_usd"] == 0
    assert summary["share_of_fraud_loss"].sum() == pytest.approx(1.0)
    assert summary.loc["high", "share_of_fraud_loss"] == pytest.approx(4234.98 / 4854.98)


def test_fraud_loss_balances_to_chargeback_file():
    transactions, chargebacks, scored = load_and_score()
    summary = summarize_results(scored, chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_duplicate_chargeback_rows_do_not_double_count_loss():
    transactions, chargebacks, scored = load_and_score()
    duplicated = pd.concat([chargebacks, chargebacks.iloc[[0]]])
    summary = summarize_results(scored, duplicated)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_report_prints_total_fraud_loss(capsys):
    analyze_fraud.main()
    output = capsys.readouterr().out
    assert "fraud_loss_usd" in output
    assert "Total fraud loss: $4,854.98" in output


# --- Group order and unmatched chargebacks -----------------------------------

def test_summary_lists_groups_high_medium_low():
    transactions, chargebacks, scored = load_and_score()
    summary = summarize_results(scored, chargebacks)
    assert summary["risk_label"].tolist() == ["high", "medium", "low"]


def test_summary_order_holds_when_a_group_is_empty():
    transactions, chargebacks, scored = load_and_score()
    no_medium = scored[scored["risk_label"] != "medium"]
    summary = summarize_results(no_medium, chargebacks)
    assert summary["risk_label"].tolist() == ["high", "low"]


def test_report_warns_about_chargebacks_with_no_matching_transaction(monkeypatch, capsys):
    accounts, transactions, chargebacks = load_inputs()
    orphan = pd.DataFrame(
        {
            "transaction_id": [77777],
            "chargeback_date": ["2026-03-20"],
            "chargeback_reason": ["fraud_claim"],
            "loss_amount_usd": [500.0],
        }
    )
    chargebacks = pd.concat([chargebacks, orphan], ignore_index=True)
    monkeypatch.setattr(
        analyze_fraud, "load_inputs", lambda: (accounts, transactions, chargebacks)
    )

    analyze_fraud.main()

    output = capsys.readouterr().out
    assert "chargeback(s) do not match any transaction" in output
    assert "77777" in output
    assert "$500.00" in output


def test_report_has_no_chargeback_warning_on_clean_data(capsys):
    analyze_fraud.main()
    assert "do not match any transaction" not in capsys.readouterr().out
