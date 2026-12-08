import pandas as pd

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
